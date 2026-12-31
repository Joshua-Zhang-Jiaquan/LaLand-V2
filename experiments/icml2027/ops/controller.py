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
    "screen": 350,
    "finalist": 150,
    "confirmation": 2400,
    "transfer": 1600,
    "evaluate": 900,
    "reserve": 200,
    "development4": 1400,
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
    visible = [j for j in jobs.values() if committed(j)]
    cards = sum(int(j["gpu_count"]) for j in visible)
    research = [
        j
        for j in visible
        if j["project_id"] == PROJECT or j["name"].startswith(("laland-v2-", "lalaland-bf16-"))
    ]
    project_cards = sum(int(j["gpu_count"]) for j in research)
    used = sum(int(j["gpu_count"]) for j in research if j["status"] == "job_running")
    return dict(
        states=states,
        committed=cards,
        available=max(0, CAP - cards),
        charged_and_reserved=charges,
        research_committed=project_cards,
        research_running=used,
        other_group_commitments=cards - project_cards,
    )


TOKENIZERS = "tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
TOKENIZER_WHEEL = "369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67"


def permitted_checkpoint(name):
    return (
        re.fullmatch(r"(?:pins/[AB]|results/[a-z0-9][a-z0-9-]{1,36})/step-[0-9]{6}\.pt", name)
        is not None
    )


def finalist_plan(private, s):
    # Never trust a job-supplied path or let this mode select an uncommitted arc.
    p = private / "locks" / s["id"] / "plan.json"
    require(
        p.resolve() == p and p.is_file() and digest(p) == s["finalist_plan"],
        "changed finalist plan",
    )
    return p


def validate_finalist_score(s):
    require(
        re.fullmatch("score-finalists(-[a-z0-9-]+)?", s["id"])
        and not any(s.get(k) for k in ("content", "position", "oracle", "language", "head_off"))
        and type(s.get("finalist_plan")) is str
        and re.fullmatch("[a-f0-9]{64}", s["finalist_plan"])
        and type(s["checkpoints"]) is list
        and 1 <= len(s["checkpoints"]) <= 8,
        "invalid finalist measurement",
    )
    pairs = {}
    for name in s["checkpoints"]:
        require(type(name) is str and permitted_checkpoint(name), "finalist payload")
        p = Path(name)
        require(
            p.parts[0] == "results" and re.fullmatch("s[0-3][0-9]-[a-z0-9-]+-s42", p.parent.name),
            "not a development finalist",
        )
        pairs.setdefault(p.parent.name, []).append(int(p.stem[-6:]))
    require(
        1 <= len(pairs) <= 4
        and all(
            steps == [2048] or (len(steps) == 2 and 512 < steps[0] < 2048 and steps[1] == 2048)
            for steps in pairs.values()
        ),
        "missing finalist endpoint",
    )


def check_inputs(private, pilot, s):
    names = []
    if s["kind"] == "diagnose":
        names = ["pins/" + s["checkpoint"]]
    elif s["kind"] == "score":
        names = s["checkpoints"]
        if "finalist_plan" in s:
            finalist_plan(private, s)
    elif s.get("teacher") is not None:
        names = [s["teacher"]]
    checks = {}
    for name in names:
        require(permitted_checkpoint(name), "not an eligible checkpoint")
        f = private / name
        require(f.resolve() == f and f.is_file(), "untracked or missing checkpoint")
        side = read(f.with_suffix(".json"))
        require(side["step"] == int(f.stem[-6:]) and side["step"] >= 128, "checkpoint identity")
        if name.startswith("results/"):
            run = f.parent.name
            require(side["recipe"]["id"] == run, "wrong run")
            attempts = sorted((private / "ledger" / run).glob("*/spec.json"))
            require(
                len(attempts) and read(attempts[-1])["phase"] in ("screen", "finalist"),
                "development only",
            )
            if "finalist_plan" in s:
                require(
                    read(attempts[-1])["phase"] == "finalist"
                    and side["seed"] == 42
                    and read(attempts[-1].parent / "closed.json")["status"] == "job_succeeded"
                    and read(f.parent / "latest.json")["step"] == 2048
                    and (f.parent / "status").read_text().strip() == "complete",
                    "incomplete finalist",
                )
            if s["kind"] == "train":
                require(side["sha256"] == s["config"]["teacher_sha256"], "teacher identity")
        else:
            require(side["arm"] == f.parent.name, "wrong pilot")
        require(digest(f) == side["sha256"], "payload mismatch")
        checks[name] = side["sha256"]
    if s["kind"] == "score" or s.get("config", {}).get("model") in ("research", "controls"):
        require(
            digest(pilot.parent / "runtime/wheels" / TOKENIZERS) == TOKENIZER_WHEEL,
            "tokenizer package",
        )
    return checks


REVIEW_MODULES = {
    "score-protected": ("conditional_reader.development", ["17-lexical"]),
    "score-context": (
        "context_dev",
        ["17-lexical", "21-local", "22-persistent", "23-latent", "24-latent-persistent"],
    ),
    "score-r8": ("context_dev", ["21-local"]),
    "score-seed": ("seed_dev", ["24-latent-persistent"]),
}


def review_mode(s):
    operation = s.get("observer")
    if operation is None and s["id"] not in REVIEW_MODULES:
        return None
    require(s["id"] in REVIEW_MODULES and operation == s["id"], "unknown review")
    module, labels = REVIEW_MODULES[operation]
    require(
        set(s)
        == {"kind", "phase", "minutes", "id", "checkpoints", "observer", "oracle", "language"}
        and not (s["oracle"] or s["language"])
        and s["checkpoints"] == [f"results/s{label}-s42/step-000512.pt" for label in labels],
        "nonmatching review",
    )
    return module


def seed_inputs(private, inputs):
    """Bind both ancillary files before reserving a node and again on dispatch."""
    name = "s24-latent-persistent-s42"
    root = private / "results" / name
    ref = f"results/{name}/step-000512.pt"
    report = private / "screen" / "reports" / (name + ".json")
    dev = root / "dev-512.json"
    require(
        set(inputs) == {ref} and all(f.resolve() == f and f.is_file() for f in (report, dev)),
        "missing S24 development input",
    )
    row = read(report)
    require(
        row["checkpoint"] == inputs[ref] and row["step"] == 512
        and row["status"] == "complete" and row["split"] == "development"
        and row["receipt"]["id"] == name
        and read(dev)["split"] == "development",
        "mismatched S24 development report",
    )
    return {"report": digest(report), "development": digest(dev)}


def train_module(s):
    """Validated teacher-bearing jobs need the one-time device adapter."""
    return "ops.latent_train" if s.get("teacher") else "training.train"


def score_module(s):
    if "observer" in s:
        return review_mode(s)
    if "finalist_plan" in s:
        return "finalist_worker"
    if s.get("content"):
        return "content_reader.development"
    if s.get("position"):
        return "evaluation.lexical"
    return "evaluation.score_checkpoint"


def validate_spec(s):
    rid = s.get("id", "")
    require(re.fullmatch("[a-z0-9][a-z0-9-]{1,36}", rid), "bad run ID")
    require(
        s["phase"] in PHASE_HOURS and type(s["minutes"]) is int and 15 <= s["minutes"] <= 2880,
        "runtime or phase",
    )
    if s["phase"] == "development4":
        from cycle_four.campaign import validate
        return validate(s)
    if s["kind"] == "qualify":
        require(
            set(s) == {"kind", "phase", "id", "minutes", "source"}
            and s["phase"] == "diagnose"
            and rid == "qualify-memory-v1"
            and s["minutes"] <= 90
            and type(s["source"]) is str
            and re.fullmatch("[0-9a-f]{64}", s["source"]),
            "invalid synthetic qualification",
        )
    elif s["kind"] == "diagnose":
        require(
            s["phase"] == "diagnose" and re.fullmatch("[AB]/step-[0-9]{6}\\.pt", s["checkpoint"]),
            "invalid checkpoint",
        )
    elif s["kind"] == "score":
        refs = s["checkpoints"]
        review_mode(s)
        if "finalist_plan" in s or rid.startswith("score-finalists"):
            validate_finalist_score(s)
        require(type(s.get("content", False)) == bool, "invalid content flag")
        if s.get("content") or rid == "score-content":
            require(
                rid == "score-content"
                and s.get("content")
                and not any(s.get(k) for k in ("language", "position", "oracle", "head_off"))
                and refs
                == [
                    f"results/{arm}/step-000512.pt"
                    for arm in ("s08-pointer-s42", "s14-index-s42", "s17-lexical-s42")
                ],
                "content audit is restricted to the frozen, live development comparison",
            )
        require(
            s["phase"] == "evaluate"
            and type(refs) == list
            and 1 <= len(refs) <= 16
            and len(set(refs)) == len(refs)
            and all(permitted_checkpoint(x) for x in refs)
            and type(s["oracle"]) == bool
            and type(s["language"]) == bool
            and type(s.get("head_off", False)) == bool
            and type(s.get("position", False)) == bool
            and (
                not s.get("position")
                or (
                    s["language"]
                    and s["oracle"]
                    and s.get("head_off")
                    and all(x.startswith("results/") for x in refs)
                )
            ),
            "invalid development score",
        )
    else:
        require(
            s["kind"] == "train"
            and s["config"]["id"] == rid
            and s["phase"] in ("screen", "finalist", "confirmation", "transfer"),
            "training spec",
        )
        teacher = s.get("teacher")
        latent = s["config"].get("architecture", {}).get("refinement") == "diffusion"
        pin = s["config"].get("teacher_sha256")
        require(
            (
                latent
                and teacher
                and teacher.startswith("results/")
                and permitted_checkpoint(teacher)
                and re.fullmatch("[a-f0-9]{64}", pin or "")
            )
            or (not latent and teacher is None and pin is None),
            "invalid teacher reference",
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


def phase_inventory(private, spec):
    """Count distinct scientific runs, including failed runs and queued commitments."""
    limits = {"screen": 38, "finalist": 4, "confirmation": 6, "transfer": 2}
    phase = spec["phase"]
    require(phase != "development4", "dedicated cycle four review required")
    if phase not in limits:
        return
    seen = set()
    for path in (private / "ledger").glob("*/*/spec.json"):
        earlier = read(path)
        if earlier["phase"] == phase:
            seen.add(earlier["id"])
    require(len(seen | {spec["id"]}) <= limits[phase], "phase run limit")
    if phase == "screen":
        require(spec["config"].get("seed", 42) == 42, "screen seed")
    if phase in ("confirmation", "transfer"):
        allowed = (42, 43, 44) if phase == "confirmation" else (45,)
        require(spec["config"]["seed"] in allowed, "unregistered seed")


def restart_boundary(last, run, spec):
    return read(last / "closed.json")["status"] == "job_succeeded"


def submit(private, pilot, template, s, commit, restart):
    rid = validate_spec(s)
    require((pilot.parent / "hl-next16/hold").exists(), "standalone hold missing")
    require(not (private / "pause").exists(), "dispatch paused")
    phase_inventory(private, s)
    run = private / "results" / rid
    base = private / "ledger" / rid
    prior = sorted(base.glob("*/request.json"))
    if s["phase"] == "finalist":
        require(restart and prior, "finalist requires a screened run")
        previous = read(prior[-1].parent / "spec.json")
        require(
            previous["phase"] in ("screen", "finalist")
            and read(run / "latest.json")["step"] >= 512,
            "incomplete finalist source",
        )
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
            restart_boundary(last, run, s)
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
    module = {
        "diagnose": "evaluation/diagnose.py",
        "train": train_module(s).replace(".", "/") + ".py",
        "qualify": "long_probe/qualify.py",
        "score": "evaluation/score_checkpoint.py",
    }[s["kind"]]
    if s["kind"] == "score":
        module = score_module(s)
        module = module.replace(".", "/") + ".py" if "." in module else module + "/__main__.py"
    require((source / "experiments/icml2027" / module).is_file(), "missing module")
    if s["kind"] == "qualify":
        import sys

        path = source / "experiments/icml2027" / module
        pin = subprocess.check_output(
            [sys.executable, "-I", "-B", str(path), "--print-source-sha256"],
            cwd=source,
            text=True,
            timeout=120,
        ).strip()
        require(pin == s["source"], "wrong qualification release")
    release = digest(source / "files.sha256")
    inputs = check_inputs(private, pilot, s)
    seed_pair = seed_inputs(private, inputs) if rid == "score-seed" else None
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
        inputs=inputs,
        phase=s["phase"],
        created=int(time.time()),
        before=snapshot["committed"],
    )
    if seed_pair is not None:
        manifest["seed_inputs"] = seed_pair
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
