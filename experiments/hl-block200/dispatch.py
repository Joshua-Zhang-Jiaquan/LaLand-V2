"""Run from a frozen private src directory with the existing per-project scheduler template."""

import os, time, subprocess, sys, fcntl, shlex, json
from pathlib import Path
from data import read, check, sha

src = Path(__file__).resolve().parent
root = src.parent
v = root.parent
qroot = v / "hl-round2"


def q(op, data):
    raw = subprocess.check_output(
        ["qz", "train", op, "--data", json.dumps(data)], text=True, timeout=45
    )
    return json.loads(raw)["Result"]


def live(req):
    states = [
        "job_running",
        "job_queuing",
        "job_pending",
        "job_creating",
        "job_starting",
        "job_scheduling",
        "job_stopping",
    ]
    page = 1
    jobs = {}
    while True:
        result = q(
            "ListJobs",
            dict(
                workspace_id=req["workspace_id"],
                scope="TASK_LIST_SCOPE_MINE",
                status_list=states,
                PageNumber=page,
                page_size=100,
            ),
        )
        rows = result["jobs"] or []
        for j in rows:
            if j["project_id"] == PROJECT or (
                j["logic_compute_group_id"] == req["logic_compute_group_id"]
                and (
                    j["status"] not in ("job_queuing", "job_pending")
                    or j["name"].startswith(("lalaland-bf16-", "laland-v2-"))
                )
            ):
                jobs[j["job_id"]] = j
        if page * 100 >= int(result["total"]):
            break
        check(rows, "incomplete scheduler listing")
        page += 1
    return list(jobs.values())


PROJECT = "project-4493c9f7-2fbf-459a-ad90-749a5a420b91"


def say(*args):
    print(time.strftime("%FT%TZ", time.gmtime()), *args, flush=True)


def permitted(jobs):
    return sum(int(j["gpu_count"]) for j in jobs) <= 8 and not any(
        j["project_id"] == PROJECT or j["name"].startswith("laland-v2-") for j in jobs
    )


def verify(j, req):
    cfg = j["framework_config"][0]
    check(
        j["gpu_count"] == 8
        and cfg["instance_count"] == 1
        and "H100" in cfg["instance_spec_price_info"]["gpu_info"]["gpu_type"],
        "GPU type",
    )
    check(
        str(j["priority_name"]) == "4"
        and all(
            j[k] == req[k]
            for k in ("name", "command", "project_id", "workspace_id", "logic_compute_group_id")
        ),
        "wrong job",
    )


def sanity(pin):
    check(
        not (root / "pause").exists() and sha(src / "files.sha256") == pin,
        "paused or source changed",
    )
    subprocess.run(["sha256sum", "--check", "--quiet", "files.sha256"], cwd=src, check=True)
    check((v / "hl-next16/hold").exists(), "legacy hold missing")
    check(
        sha(root / "screen/tokens.u32")
        == "5e350f67b2a0a407178cf303e8bca8e6e97ad3b9ceb34d5ed924fa9990fd7e8d",
        "screen tokens",
    )
    check(
        sha(root / "screen/rows.json")
        == "f5a040d126ca5d092492c495edad43ba7b72070e77873a4e0782d385042564da",
        "screen labels",
    )
    check(
        "passed" in (root / "test.log").read_text()
        and "match serial" in (root / "ddp.log").read_text()
        and (root / "check16.log").read_text().count("16K preflight ") == 2,
        "local tests",
    )


def current(req):
    jid = read(qroot / "receipt.json")["Result"]["job_id"]
    j = q("GetJob", dict(job_id=jid))
    verify(j, req)
    if j["status"] == "job_running":
        return False
    check(
        j["status"] == "job_succeeded"
        and (qroot / "a01/status").read_text().strip() == "complete"
        and (qroot / "a01/exit").read_text().split()[0] == "0",
        "4K training did not finish cleanly",
    )
    for arm in "ABCD":
        p = qroot / "a01" / arm / "train"
        s = read(p / "summary.json")
        check(
            s["updates"] == 296
            and read(p / "step-00001250/complete.json")["digest"] == s["checkpoint"],
            "4K summary mismatch",
        )
    return True


def read_status(template):
    if not current(template):
        return "waiting for D"
    receipts = sorted(root.glob("request-*.json"))
    if receipts:
        prior = receipts[-1]
        r = read(prior.with_name(prior.name.replace("request", "receipt")))
        j = q("GetJob", dict(job_id=r["Result"]["job_id"]))
        verify(j, read(prior))
        if j["status"] in [
            "job_running",
            "job_creating",
            "job_queuing",
            "job_starting",
            "job_pending",
            "job_scheduling",
        ]:
            return j["status"]
        check(j["status"] == "job_succeeded", "stopped or failed, review required")
        status = (root / "run/status").read_text().strip()
        if status in ("complete", "held at development gate"):
            return status
        if status.startswith("awaiting data "):
            if not (root / status.split()[-1] / "release.json").exists():
                return status
        else:
            check(status == "paused at checkpoint", "unexpected completion")
    if not permitted(live(template)):
        return "waiting for GPU quota"
    return "ready"


def submit(template, pin):
    sanity(pin)
    count = len(list(root.glob("request-*.json")))
    tag = f"{count+1:03d}"
    req = dict(
        template,
        name="laland-v2-hl200-block-16k-" + tag,
        description="H/L 200M masked blocks, A/B attention then gated long-context continuation",
        command=shlex.join(["bash", str(src / "launch.sh")]),
    )
    check(int(req["max_running_time_ms"]) == 48 * 3600000, "runtime cap")
    if not permitted(live(req)) or (root / "pause").exists():
        return
    path = root / f"request-{tag}.json"
    with path.open("x") as f:
        json.dump(req, f)
    # Never retry an ambiguous submission.
    raw = subprocess.check_output(
        ["qz", "train", "CreateJob", "--data", "@" + str(path)], text=True, timeout=90
    )
    with (root / f"receipt-{tag}.json").open("x") as f:
        f.write(raw)
    jid = json.loads(raw)["Result"]["job_id"]
    say("submitted", jid)
    verify(q("GetJob", dict(job_id=jid)), req)


def wait_for_poll():
    for _ in range(120):
        if (root / "pause").exists():
            break
        time.sleep(1)


def main():
    os.umask(0o077)
    check(src.name == "src" and root.name == "hl-block200", "use frozen private copy")
    lock = (root / "dispatch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    req = read(qroot / "job.json")
    check(
        req["project_id"] == PROJECT
        and str(req["task_priority"]) == "4"
        and req["logic_compute_group_id"] == "lcg-4480b58c-3018-4e3c-8790-e27eda56f200",
        "project",
    )
    pin = sha(src / "files.sha256")
    sanity(pin)
    while not (root / "pause").exists():
        try:
            status = read_status(req)
        except (subprocess.SubprocessError, json.JSONDecodeError):
            say("scheduler read failed")
            wait_for_poll()
            continue
        say(status)
        if status in ("complete", "held at development gate"):
            return
        if status == "ready":
            submit(req, pin)
        wait_for_poll()


if __name__ == "__main__":
    main()
