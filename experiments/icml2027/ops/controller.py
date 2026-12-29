"""Single-writer, one-shot admission for four independent H100 workers.

Use the pre-existing private training template for the approved project. Keep
credentials in qz and local workload files outside git. No scheduling on import.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

PROJECT = "project-4493c9f7-2fbf-459a-ad90-749a5a420b91"
GROUP = "lcg-4480b58c-3018-4e3c-8790-e27eda56f200"
BRANCH = "codex/laland-v2-icml2027"
CAP = 32
ACTIVE = (
    "job_running",
    "job_creating",
    "job_pending",
    "job_queuing",
    "job_scheduling",
    "job_starting",
    "job_stopping",
)
TERMINAL = ("job_stopped", "job_succeeded", "job_failed", "job_abnormal")
PHASE_HOURS = {
    "diagnose": 500,
    "screen": 900,
    "finalist": 500,
    "confirmation": 2400,
    "transfer": 1600,
    "evaluate": 900,
    "reserve": 700,
}
REPO = Path(__file__).resolve().parents[3]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value, exclusive=False):
    """Publish whole files only, including across controller interruption."""
    buf = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    if exclusive:
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    else:
        tmp.replace(path)


def q(op, data):
    argument = "@" + str(data) if isinstance(data, Path) else json.dumps(data)
    raw = subprocess.check_output(["qz", "train", op, "--data", argument], text=True, timeout=90)
    obj = json.loads(raw)
    if "Result" not in obj:
        # Scheduler messages may include private request data.
        raise RuntimeError(
            f"{op} failed ({obj.get('ResponseMetadata',{}).get('Error',{}).get('Code','unknown')})"
        )
    return obj["Result"]


def committed(j):
    if j["status"] not in ACTIVE:
        return False
    return (
        j["project_id"] == PROJECT
        or j["logic_compute_group_id"] == GROUP
        or j["name"].startswith(("laland-v2-", "lalaland-bf16-"))
    )


def list_mine(req, active_only=True):
    page = 1
    seen = {}
    while True:
        params = dict(
            workspace_id=req["workspace_id"],
            scope="TASK_LIST_SCOPE_MINE",
            PageNumber=page,
            page_size=100,
        )
        if active_only:
            params["status_list"] = list(ACTIVE)
        result = q("ListJobs", params)
        rows = result["jobs"] or []
        for j in rows:
            seen[j["job_id"]] = j
        if page * 100 >= int(result["total"]):
            break
        require(rows, "scheduler pagination incomplete")
        page += 1
    return seen


def verify(j, req):
    require(
        all(
            j[k] == req[k]
            for k in ["command", "workspace_id", "project_id", "logic_compute_group_id", "name"]
        ),
        "job identity mismatch",
    )
    cfg = j["framework_config"][0]
    require(
        j["gpu_count"] == 8
        and len(j["framework_config"]) == 1
        and cfg["instance_count"] == 1
        and "H100" in cfg["instance_spec_price_info"]["gpu_info"]["gpu_type"]
        and str(j["priority_name"]) == "4"
        and int(j["max_running_time_ms"]) == int(req["max_running_time_ms"]),
        "scheduler resources mismatch",
    )


def validate_template(req, reference):
    require(
        req["project_id"] == PROJECT
        and req["logic_compute_group_id"] == GROUP
        and str(req["task_priority"]) == "4"
        and req["framework"] == "pytorch"
        and req["framework_config"][0]["instance_count"] == 1
        and int(req["max_running_time_ms"]) == 172800000,
        "invalid training template",
    )
    verify(reference, req)


def recover_receipt(directory, req):
    receipt = directory / "receipt.json"
    if receipt.exists():
        return read(receipt)["job_id"]
    matches = [
        j
        for j in list_mine(req, False).values()
        if j.get("name") == req["name"] and j.get("project_id") == PROJECT
    ]
    require(len(matches) == 1, f"ambiguous {req['name']} submission, reconcile before reuse")
    job = q("GetJob", dict(job_id=matches[0]["job_id"]))
    verify(job, req)
    save(receipt, dict(job_id=job["job_id"], reconciled=True), True)
    return job["job_id"]


def hours(j):
    return 8 * int(j.get("running_time_ms") or 0) / 3600000


def account(private, template, pilot):
    jobs = list_mine(template)
    charges = {p: 0.0 for p in PHASE_HOURS}
    states = {}

    def observe(j, phase, run):
        require(j["status"] in ACTIVE + TERMINAL, "unknown scheduler state")
        charges[phase] += hours(j)
        jobs[j["job_id"]] = j
        states[run] = dict(id=j["job_id"], status=j["status"], hours=round(hours(j), 5))

    for p in sorted(pilot.glob("receipt-*.json")):
        jid = read(p)["Result"]["job_id"]
        observe(q("GetJob", dict(job_id=jid)), "diagnose", p.stem)
    for path in sorted((private / "ledger").glob("*/*/request.json")):
        work = path.parent
        req = read(path)
        jid = recover_receipt(work, req)
        record = work / "closed.json"
        if record.exists():
            j = read(record)
            require(j["job_id"] == jid and j["status"] in TERMINAL, "terminal receipt")
        else:
            j = q("GetJob", dict(job_id=jid))
            verify(j, req)
            if j["status"] in TERMINAL:
                save(record, {k: j.get(k) for k in ["job_id", "status", "running_time_ms"]}, True)
        manifest = read(work / "manifest.json")
        observe(j, manifest["phase"], manifest["name"])
        if j["status"] in ACTIVE:
            charges[manifest["phase"]] += max(
                0, 8 * int(req["max_running_time_ms"]) / 3600000 - hours(j)
            )
    cards = sum(int(j["gpu_count"]) for j in jobs.values() if committed(j))
    return dict(
        states=states, committed=cards, available=max(0, CAP - cards), charged_and_reserved=charges
    )


def validate_spec(s):
    rid = s.get("id", "")
    require(re.fullmatch("[a-z0-9][a-z0-9-]{1,36}", rid), "bad run ID")
    require(
        s["phase"] in PHASE_HOURS and type(s["minutes"]) is int and 15 <= s["minutes"] <= 2880,
        "runtime or phase",
    )
    if s["kind"] == "diagnose":
        require(
            s["phase"] == "diagnose" and re.fullmatch("[AB]/step-[0-9]{6}\\.pt", s["checkpoint"]),
            "invalid checkpoint",
        )
    else:
        require(
            s["kind"] == "train"
            and s["config"]["id"] == rid
            and s["phase"] in ("screen", "finalist", "confirmation", "transfer"),
            "training spec",
        )
        max_steps = {"screen": 512, "finalist": 2048, "confirmation": 11778, "transfer": 11778}
        require(1 <= s["config"]["steps"] <= max_steps[s["phase"]], "phase exceeds budget")
    return rid


def eligible(snapshot, s):
    require(snapshot["committed"] + 8 <= CAP, "GPU commitment limit")
    funds = snapshot["charged_and_reserved"]
    reserve = s["minutes"] * 8 / 60
    require(sum(funds.values()) + reserve <= sum(PHASE_HOURS.values()), "research budget exhausted")
    require(funds[s["phase"]] + reserve <= PHASE_HOURS[s["phase"]], "phase budget, review required")
    require(
        not any(
            v["status"] in ACTIVE and k.startswith(s["id"] + "/")
            for k, v in snapshot["states"].items()
        ),
        "duplicate worker",
    )


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def freeze(private, commit):
    """Stage committed bytes only. Avoid dependence on modified working trees."""
    require(re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", commit), "bad commit")
    base = private / "release"
    final = base / commit
    if final.exists():
        subprocess.run(["sha256sum", "--check", "--quiet", "files.sha256"], cwd=final, check=True)
        return final
    head = git("ls-remote", "--heads", "origin", "refs/heads/" + BRANCH).split()[0]
    git("merge-base", "--is-ancestor", commit, head)
    with tempfile.TemporaryDirectory(dir=base) as d:
        stage = Path(d) / "code"
        stage.mkdir()
        lines = []
        for file in git(
            "ls-tree",
            "-r",
            "--name-only",
            commit,
            "experiments/hl-block200",
            "experiments/icml2027",
        ).splitlines():
            if not file.endswith((".py", ".sh", ".json")) or "tests" in file.split("/"):
                continue
            require(re.fullmatch(r"[A-Za-z0-9_./-]+", file), "unsafe release name")
            path = stage / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                subprocess.check_output(["git", "-C", str(REPO), "show", commit + ":" + file])
            )
            lines.append(f"{digest(path)}  {file}\n")
        require(lines and (stage / "experiments/icml2027/ops/worker.sh").exists(), "missing worker")
        (stage / "files.sha256").write_text("".join(lines))
        stage.rename(final)
    return final


def submit(private, pilot, template, s, commit, restart):
    rid = validate_spec(s)
    require((pilot.parent / "hl-next16/hold").exists(), "standalone hold missing")
    require(not (private / "pause").exists(), "dispatch paused")
    run = private / "results" / rid
    base = private / "ledger" / rid
    prior = sorted(base.glob("*/request.json"))
    if prior:
        require(restart, "previous attempt already exists")
        last = prior[-1].parent
        old = read(last / "spec.json")
        require(
            s["kind"] == "train"
            and s["kind"] == old["kind"]
            and read(last / "manifest.json")["commit"] == commit,
            "training resume identity",
        )
        require(
            read(last / "closed.json")["status"] == "job_succeeded"
            and (run / "status").read_text().strip() in ("paused at checkpoint", "complete"),
            "no clean restart boundary",
        )
        require(
            {k: v for k, v in old["config"].items() if k != "steps"}
            == {k: v for k, v in s["config"].items() if k != "steps"}
            and s["config"]["steps"] > read(run / "latest.json")["step"],
            "wrong resume config, or already complete",
        )
    else:
        require(not restart and not run.exists(), "untracked run or missing attempt")
    if s["phase"] in ("confirmation", "transfer"):
        lock = read(private / "locks" / (s["phase"] + ".json"))
        require(commit == lock["commit"] and s in lock["approved"], "candidate not locked")
    source = freeze(private, commit)
    module = {"diagnose": "evaluation/diagnose.py", "train": "training/train.py"}[s["kind"]]
    require((source / "experiments/icml2027" / module).is_file(), "missing module")
    release = digest(source / "files.sha256")
    if s["kind"] == "diagnose":
        ck = private / "pins" / s["checkpoint"]
        require(digest(ck) == read(ck.with_suffix(".json"))["sha256"], "checkpoint checksum")
    snapshot = account(private, template, pilot)
    eligible(snapshot, s)
    attempt = f"{len(prior)+1:03d}"
    work = base / attempt
    work.mkdir(parents=True, exist_ok=True)
    save(work / "spec.json", s)
    if s["kind"] == "train":
        save(work / "config.json", s["config"])
    manifest = dict(
        name=rid + "/" + attempt,
        commit=commit,
        release=release,
        spec=digest(work / "spec.json"),
        phase=s["phase"],
        created=int(time.time()),
        before=snapshot["committed"],
    )
    save(work / "manifest.json", manifest)
    cmd = shlex.join(
        [
            "bash",
            str(source / "experiments/icml2027/ops/worker.sh"),
            str(work),
            str(private),
            str(pilot),
            digest(work / "manifest.json"),
        ]
    )
    req = dict(
        template,
        name=f"laland-v2-ic27-{rid}-{attempt}",
        description="LaLand-V2 development " + s["phase"] + " " + rid,
        command=cmd,
        max_running_time_ms=str(s["minutes"] * 60000),
    )
    require(not (private / "pause").exists(), "dispatch paused")
    save(work / "request.json", req, True)
    res = q("CreateJob", work / "request.json")
    save(work / "receipt.json", res, True)
    j = q("GetJob", dict(job_id=res["job_id"]))
    verify(j, req)
    return dict(
        run=rid,
        job=j["job_id"],
        name=j["name"],
        status=j["status"],
        committed_before=snapshot["committed"],
    )


def main():
    os.umask(0o077)
    a = argparse.ArgumentParser()
    a.add_argument("--private", required=True, type=Path)
    a.add_argument("--pilot", required=True, type=Path)
    a.add_argument("--commit")
    a.add_argument("--restart", action="store_true")
    a.add_argument("--submit", type=Path)
    args = a.parse_args()
    private = args.private.resolve()
    pilot = args.pilot.resolve()
    require(
        not private.is_relative_to(REPO) and not pilot.is_relative_to(REPO),
        "private root inside source",
    )
    private.mkdir(parents=True, exist_ok=True)
    with (private / "dispatch.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in ["ledger", "release", "results", "pins"]:
            (private / folder).mkdir(exist_ok=True)
        template = read(pilot / "request-003.json")
        validate_template(
            template, q("GetJob", dict(job_id=read(pilot / "receipt-003.json")["Result"]["job_id"]))
        )
        info = account(private, template, pilot)
        if args.submit:
            s = read(args.submit)
            validate_spec(s)
            eligible(info, s)
            info = submit(
                private, pilot, template, s, args.commit or git("rev-parse", "HEAD"), args.restart
            )
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
