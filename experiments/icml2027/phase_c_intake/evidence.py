"""Build a single-use continuation descriptor from a closed history."""

import shlex
from pathlib import Path

from data import check
from evaluation.long_context import digest, is_hash
from finalist_dev import reports
from long_training.__main__ import verify_optimizer
from nomination import monitor
from ops import controller as ops
from training import config
from . import review as r
from .preserve import prefix as preserved_prefix, preservation

VERSION = "phase-c-intake-v3"
PRELUDE = Path(__file__).with_name("prelude.py")

# Execute only the verified bytes. Workers need no checkout or editable launcher path.
BOOT = (
    "import hashlib,json,pathlib,sys;"
    "p=pathlib.Path(sys.argv[1])/'manifest.json';"
    "p.is_file() and p.resolve()==p or sys.exit('invalid manifest');"
    "raw=p.read_bytes();"
    "hashlib.sha256(raw).hexdigest()==sys.argv[4] or sys.exit('changed manifest');"
    "code=json.loads(raw)['prelude'].encode();"
    "hashlib.sha256(code).hexdigest()==sys.argv[5] or sys.exit('changed prelude');"
    "ns={};exec(compile(code,'<phase-c-prelude>','exec'),ns);ns['start_verified'](raw,sys.argv[1:],ns)"
)


def preflight():
    adapter = Path(__file__).with_name("queued.py")
    return r.file(PRELUDE).read_bytes() + b"\n" + r.file(adapter).read_bytes()


def launcher(releases):
    files = {**releases, "long-dev": config.LONG_DEV}
    return dict(
        source=r.sha(preflight()),
        wheel=ops.TOKENIZERS,
        wheel_sha256=ops.TOKENIZER_WHEEL,
        packages=sorted(files),
        inventory=digest(files),
    )


def guarded_command(argv):
    """Wrap only the admitted finalist worker. Replay from the original operation and manifest."""
    shell, worker, work, private, pilot, pin = argv
    path = r.file(Path(work) / "manifest.json")
    m = r.load(path)
    op = r.pinned(Path(private) / "locks/phase-c", m["phase_c"]["operation"])
    source = op["launcher"]["source"]
    original = Path(private) / "release" / op["commit"] / "experiments/icml2027/ops/worker.sh"
    check(
        shell == "bash"
        and worker == str(original)
        and ops.digest(path) == pin
        and r.sha(m["prelude"].encode()) == source,
        "unapproved continuation launcher",
    )
    return shlex.join(["python", "-I", "-B", "-S", "-c", BOOT, work, private, pilot, pin, source])


def release(private, screen):
    """Use only the locally staged screen tree. Never fetch a newer worker."""
    root = private / "release" / screen["commit"]
    manifest = r.file(root / "files.sha256")
    check(ops.digest(manifest) == screen["release"], "changed screen release")
    allowed = {manifest}
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        path = root / name
        check(
            name.startswith(("experiments/icml2027/", "experiments/hl-block200/"))
            and path.is_relative_to(root)
            and path not in allowed
            and ops.digest(r.file(path)) == expected,
            "changed worker file",
        )
        allowed.add(path)
    check(
        root / "experiments/icml2027/ops/worker.sh" in allowed
        and all(not p.is_symlink() and (p.is_dir() or p in allowed) for p in root.rglob("*")),
        "untracked release file",
    )
    return root


def checked_payload(folder, step, recipe):
    """Check every retained payload once, including its embedded metadata and AdamW counters."""
    path = r.file(folder / f"step-{step:06d}.pt").with_suffix(".json")
    meta = r.load(path)
    check(
        type(step) is int
        and 512 <= step <= 2048
        and type(meta["step"]) is int
        and meta["step"] == step
        and meta["tokens"] == step * 524288
        and is_hash(meta["sha256"]),
        "invalid retention cursor",
    )
    verify_optimizer(folder, recipe, step)
    check(meta == r.load(path), "changed checkpoint metadata during optimizer check")
    return meta


def published_at(step, meta, trace, recipe):
    if step % 128 == 0 or step in recipe.pin_steps or str(step) in trace["exits"]:
        return
    # Only an actual trainer pin can trigger a non-grid save. The external
    # retention list protects files from pruning without creating a save.
    # The previous recorded clock can include evaluation after the cost decision.
    # An actual crossing can therefore be published one update later.
    cost = meta.get("cost_steps", {})
    check(
        step in meta.get("pins", ())
        and any(
            type(cost.get(str(h))) is int
            and cost[str(h)] == step
            and trace["hours"][step - 3] < h <= meta["hours"]
            for h in recipe.pin_hours
        ),
        "unexplained off-grid publication",
    )


def retained(folder, releases, trace, screen, recipe):
    published = [s for s in trace["published"] if s >= 512]
    out = {}
    for step in published:
        meta = checked_payload(folder, step, recipe)
        published_at(step, meta, trace, recipe)
        check(
            all(v == screen[k] for k, v in reports.cursor(meta, releases).items())
            and not meta.get("blocked")
            and meta["hours"] == trace["hours"][step - 1],
            "checkpoint identity or trainer clock",
        )
        if step == 512:
            check(digest(meta) == screen["receipt"], "screen checkpoint changed")
            check(
                ops.digest(r.file(folder / "execution-16384.json"))
                == meta["replays"]["0"]["execution_sha256"],
                "execution record changed",
            )
            base = meta
        check(
            meta["annotations"] == base["annotations"] and meta["replays"] == base["replays"],
            "changed training inputs or qualification",
        )
        out[str(step)] = digest(meta)
    check(
        r.load(folder / "latest.json")
        == dict(step=step, sha256=meta["sha256"], file=f"step-{step:06d}.pt"),
        "wrong latest checkpoint",
    )
    return out


def request(template, private, pilot, work, spec, screen):
    worker = private / "release" / screen["commit"] / "experiments/icml2027/ops/worker.sh"
    join = (
        guarded_command if spec["phase"] == "finalist" and spec["kind"] == "train" else shlex.join
    )
    cmd = join(
        [
            "bash",
            str(worker),
            str(work),
            str(private),
            str(pilot),
            ops.digest(r.file(work / "manifest.json")),
        ]
    )
    return dict(
        template,
        name=f"laland-v2-ic27-{spec['id']}-{work.name}",
        description=f"LaLand-V2 development {spec['phase']} {spec['id']}",
        command=cmd,
        max_running_time_ms=str(spec["minutes"] * 60000),
    )


def ledger(
    private,
    pilot,
    template,
    root,
    admission,
    name,
    original,
    spec,
    screen,
    spec_sha,
    prefix,
    retained,
    preserved,
    pins,
    launch,
):
    """Advance through every scheduler receipt and its corresponding trainer exit."""
    base = private / "ledger" / name
    works = sorted(p for p in base.iterdir() if p.is_dir())
    check(
        [p.name for p in works] == [f"{i+1:03d}" for i in range(len(prefix))],
        "missing or unresolved ledger attempt",
    )
    history = []
    tokens = set()
    prior = None
    screen_hours = 0.0
    inputs = {spec["teacher"]: spec["config"]["teacher_sha256"]} if spec.get("teacher") else {}
    for work, step in zip(works, prefix, strict=True):
        saved = r.load(work / "spec.json")
        manifest = r.load(work / "manifest.json")
        req = r.load(work / "request.json")
        job = r.load(work / "receipt.json")["job_id"]
        closed = r.load(work / "closed.json")
        exit_file = r.file(work / "exit")
        check(
            job
            and job not in tokens
            and job == closed["job_id"]
            and closed["status"] == "job_succeeded"
            and int(closed["running_time_ms"]) > 0
            and exit_file.read_text().split()[0] == "0",
            "unfinished or duplicate scheduler attempt",
        )
        tokens.add(job)
        check(
            digest(saved) == digest(original if step <= 512 else spec)
            and digest(saved["config"]) == digest(r.load(work / "config.json"))
            and manifest["name"] == name + "/" + work.name
            and manifest["phase"] == saved["phase"]
            and manifest["commit"] == screen["commit"]
            and manifest["release"] == screen["release"]
            and manifest["spec"] == ops.digest(work / "spec.json")
            and manifest["inputs"] == inputs
            and req == request(template, private, pilot, work, saved, screen),
            "changed scheduler lineage",
        )
        if step <= 512:
            screen_hours += ops.hours(closed)
            check(
                manifest["spec"] == spec_sha
                and "phase_c" not in manifest
                and (step < 512 or screen_hours == screen["scheduler_hours"]),
                "screen ledger mismatch",
            )
        else:
            gate = manifest["phase_c"]
            approved = r.pinned(root, gate["operation"])
            check(
                gate == dict(**admission, operation=digest(approved))
                and all(approved[k] == v for k, v in {**admission, **prefix[prior]}.items())
                and approved["name"] == name
                and approved["step"] == prior
                and approved["attempt"] == work.name
                and approved["ledger"] == digest(history)
                and approved["template"] == digest(template)
                and approved["spec"] == digest(spec)
                and approved["launcher"] == launch
                and approved["retained"] == {k: v for k, v in retained.items() if int(k) <= prior}
                and approved["preserved"] == preserved_prefix(preserved, prior, len(history))
                and set(approved["protect"]) <= set(pins),
                "unreviewed continuation or lost pin",
            )
        history.append(
            {
                k: ops.digest(work / k)
                for k in (
                    "spec.json",
                    "config.json",
                    "manifest.json",
                    "request.json",
                    "receipt.json",
                    "closed.json",
                    "exit",
                )
            }
        )
        prior = step
    return digest(history)


def cohort(private, root, admission, proposal):
    """All arms use one irreversible shortlist. Reject unwrapped earlier attempts."""
    target = root / "active.json"
    if target.exists() or target.is_symlink():
        check(r.load(target) == admission, "another shortlist already active")
    for path in (private / "ledger").glob("*/*/spec.json"):
        s = r.load(path)
        if s["phase"] != "finalist":
            continue
        manifest = r.load(path.parent / "manifest.json")
        gate = manifest.get("phase_c", {})
        check(
            target.is_file()
            and path.parent.parent.name == s["id"]
            and s == proposal["specs"].get(s["id"])
            and is_hash(gate.get("operation"))
            and gate == dict(**admission, operation=gate["operation"]),
            "foreign or unreviewed finalist",
        )
        approved = r.pinned(root, gate["operation"])
        check(
            approved["name"] == s["id"]
            and approved["attempt"] == path.parent.name
            and approved["spec"] == digest(s)
            and all(approved[k] == v for k, v in admission.items()),
            "changed sibling approval",
        )


def build(private, pilot, template, approval, shortlist, name, *, terminal=False):
    root = private / "locks/phase-c"
    proposal = r.pinned(root, approval)
    releases = config.releases(pilot)
    screen, summary, original = r.campaign(proposal, approval, shortlist, name, releases)
    spec = proposal["specs"][name]
    admission = dict(
        version=VERSION, approval=approval, shortlist=shortlist, implementation=r.source()
    )
    cohort(private, root, admission, proposal)
    folder = private / "results" / name
    check(
        folder.resolve() == folder
        and not (folder / "pause").exists()
        and not (folder / "pause").is_symlink()
        and not (folder / "blocked.json").exists(),
        "clear any reviewed run pause before resuming",
    )
    result, spec_sha = r.snapshot(private, screen, releases, original)
    trace, prefix, match = r.history(
        folder, screen, summary, result, proposal["shortlist"], shortlist
    )
    step = max(prefix)
    check(
        (step == 2048) is terminal
        and r.file(folder / "status").read_text().strip()
        == ("complete" if step in (512, 2048) else "paused at checkpoint"),
        "no clean restart boundary",
    )
    kept = retained(folder, releases, trace, screen, config.Recipe(**spec["config"]))
    preserved = preservation(private, name, screen, step)
    path = folder / "pins.json"
    pins = r.load(path) if path.exists() or path.is_symlink() else []
    protect = monitor.retention(step, pins)
    protect = sorted(set(protect) | set(map(int, kept)))
    launch = launcher(releases)
    ledger_sha = ledger(
        private,
        pilot,
        template,
        root,
        admission,
        name,
        original,
        spec,
        screen,
        spec_sha,
        prefix,
        kept,
        preserved,
        pins,
        launch,
    )
    if terminal:
        release(private, screen)
        ops.check_inputs(private, pilot, spec)
        internal = r.load(folder / "step-002048.json").get("pins", [])
        check(
            match["eligible"] and set(protect) <= set(pins) | set(internal),
            "unprotected terminal crossing",
        )
        points = sorted({match["published"]["step"], 2048})
        names = [f"results/{name}/step-{j:06d}.pt" for j in points]
        payload = dict(
            **admission,
            **prefix[step],
            name=name,
            ledger=ledger_sha,
            match=match,
            retained=kept,
            preserved=preserved,
            checkpoints=names,
            pins=[r.load((private / n).with_suffix(".json"))["sha256"] for n in names],
        )
        return dict(evidence=payload, evidence_sha256=digest(payload), dispatched=False)
    op = dict(
        **admission,
        **prefix[step],
        name=name,
        spec=digest(spec),
        template=digest(template),
        commit=screen["commit"],
        release=screen["release"],
        attempt=f"{len(prefix)+1:03d}",
        step=step,
        retained=kept,
        preserved=preserved,
        ledger=ledger_sha,
        match=match,
        prior_pins=digest(pins),
        protect=protect,
        launcher=launch,
        reserve_gpu_hours=spec["minutes"] * 8 / 60,
    )
    return op, admission, spec, screen
