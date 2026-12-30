"""Retain the private inputs to the original and terminal operations reports."""

from pathlib import Path

from data import check
from evaluation.long_context import digest
from nomination import linear
from ops import controller, report
from . import review as r


def prefix(files, step, attempts):
    """Select the immutable evidence visible at an earlier clean exit."""

    def visible(key):
        path = Path(key)
        if path.name == "gpu.csv":
            return int(path.parent.name) <= attempts
        if path.name.startswith("dev-"):
            return int(path.stem[4:]) <= step
        return True

    return {k: v for k, v in files.items() if visible(k)}


def preservation(private, name, screen, step):
    """Verify the committed report prefix and bind its non-regenerated inputs.

    The trainer rewrites run.json and both profiles on resume. It never reconstructs
    the replay file, old development rows or telemetry. A pause can fall between
    evaluations and has no complete operations report of its own.
    """
    run = private / "results" / name
    saved = private / "screen/reports" / (name + ".json")
    replay = run / "replay-16384.json"
    ledger = private / "ledger" / name
    side = r.load(run / f"step-{step:06d}.json")
    rows = report.history(run, step)
    dev = {j["step"]: j for j in rows if "dev" in j}
    required = set(range(128, step + 1, 128))
    required.update(i for i in side.get("cost_steps", {}).values() if i > 2)
    check(
        screen["id"] == name
        and 512 <= step <= 2048
        and side["step"] == step
        and required <= dev.keys()
        and all(row.get("dev_metric") == "causal" for row in dev.values()),
        "missing or noncausal development record",
    )
    paths = {saved, replay, ledger / f"{screen['attempts']:03d}/gpu.csv"}
    paths.update(ledger.glob("*/gpu.csv"))
    paths.update(run / f"dev-{i}.json" for i in dev)

    def hashes():
        return {str(p.relative_to(private)): controller.digest(r.file(p)) for p in sorted(paths)}

    bound = hashes()
    check(
        digest(r.load(saved)) == screen["aggregate"]
        and digest(r.load(replay)) == digest(side["replays"]["0"]),
        "changed original report or replay",
    )
    for i, row in dev.items():
        check(r.load(run / f"dev-{i}.json")["hours"] == row["hours"], "development clock drift")

    if step in (512, 2048):
        for item in ("run.json", "profile-16384.json", "cost-profile-16384.json"):
            r.file(run / item)
        roll = linear.research(private, name)
        if step == 512:
            check(digest(roll) == screen["aggregate"], "unreproducible screen report")
    else:
        roll = report.rollup(run, step)
    points = {str(x["last"]): digest(x) for x in roll["intervals"] if x["last"] <= 512}
    check(
        roll["step"] == step and points == screen["intervals"] and bound == hashes(),
        "changed screen intervals or reporting inputs",
    )
    return bound
