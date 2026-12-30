"""One read-only timing observation of a reviewed finalist. Never operates a job."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .observation import observe, require, sha
from .projection import project


def paired(folder):
    paths = (folder / "training.jsonl", folder / "cost.jsonl")
    require(all(p.is_file() and p.resolve() == p for p in paths), "missing or redirected log")
    data = tuple(p.read_bytes() for p in paths)
    require(tuple(p.read_bytes() for p in reversed(paths)) == data[::-1], "log changed, read again")
    return data


def report(train, cost, summary, target, *, restart=0.0, known_pause=False, alarm_seen=True):
    sample = observe(train, cost, summary)
    n = len(sample["hours"])
    if known_pause:
        require(
            n > 512 and sample["published"][-1] != n and sample["exit_hours"] is None,
            "already published or exited",
        )
        sample["pending"] = True
    result = project(
        summary["rate_estimates"],
        target=target,
        restart_hours=restart,
        alarm_seen=alarm_seen,
        **sample,
    )
    return dict(
        name=summary["name"],
        training_sha256=sha(train),
        costs_sha256=sha(cost),
        known_pause=known_pause,
        alarm_seen=alarm_seen,
        forecast=result,
    )


def authorized(a):
    from phase_c_intake import review
    from training.config import releases
    from evaluation.long_context import is_hash

    require(
        is_hash(a.approval) and is_hash(a.shortlist) and a.private.resolve() == a.private,
        "canonical private path and both approvals required",
    )
    root = a.private / "locks/phase-c"
    proposal = review.pinned(root, a.approval)
    screen, summary, spec = review.campaign(
        proposal, a.approval, a.shortlist, a.name, releases(a.pilot)
    )
    require(
        screen["id"] == summary["name"] == a.name and spec["config"]["pin_hours"] == [1.0],
        "unexpected experiment or alarm",
    )
    folder = a.private / "results" / a.name
    original = review.load(folder / "step-000512.json")
    require(
        original["sha256"] == screen["checkpoint"] and original["step"] == 512,
        "changed initial checkpoint",
    )
    data = paired(folder)
    observed = observe(*data, summary)
    step = observed["published"][-1]
    meta = review.load(folder / f"step-{step:06d}.json")
    alarm = meta["cost_steps"].get("1.0")
    require(
        meta["step"] == step
        and meta["hours"] == observed["hours"][step - 1]
        and meta["recipe"] == original["recipe"]
        and set(meta["cost_steps"]) <= {"1.0"}
        and (
            not meta["cost_steps"]
            or (
                type(alarm) is int
                and alarm in observed["published"]
                and observed["hours"][alarm - 1] >= 1
            )
        )
        and ("1.0" not in original["cost_steps"] or alarm == original["cost_steps"]["1.0"]),
        "unverified alarm history",
    )
    target = proposal["shortlist"]["target_hours"]
    observation = report(
        *data,
        summary,
        target,
        restart=a.restart_hours,
        known_pause=a.pending_pause,
        alarm_seen=alarm is not None,
    )
    require(paired(folder) == data, "log advanced during observation")
    return dict(approval=a.approval, shortlist=a.shortlist, **observation)


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("private", "pilot"):
        cli.add_argument("--" + k, type=Path, required=True)
    for k in ("approval", "shortlist", "name"):
        cli.add_argument("--" + k, required=True)
    cli.add_argument("--restart-hours", type=float, default=0.0)
    cli.add_argument(
        "--pending-pause",
        action="store_true",
        help="Use only when the current update is known to be saving off-grid",
    )
    print(json.dumps(authorized(cli.parse_args()), allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
