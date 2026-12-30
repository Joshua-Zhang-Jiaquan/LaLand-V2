"""Account for S16's disabled sparse read in the two frozen report validators.

The worker returns its full additive state before any subtraction. Its execution
record has no mass audit. Verify the exact registered S16 inputs and require
this field to be absent, even on individual workers. Never synthesize a zero.
"""

from dataclasses import asdict
import json
import math

from analysis_dev import screens
from architecture import preset
from campaign import matrix
from confirmation_training.binding import bind
from data import check
from evaluation.long_context import digest as commitment, is_hash
from finalist_dev import clocks, reports
from ops import report as frozen
from ops.controller import digest, read, require
from ops.report import attempt, history, rollup, steady
from training import config

NAME = "s16-linear-s42"


def _registered():
    label = "16-linear"
    spec = matrix.experiment(label, matrix.catalog()[label], screens.SUBJECT)
    cfg = spec["config"]
    check(
        spec["id"] == NAME
        and cfg["model"] == "research"
        and cfg["architecture"]["retrieval"] == "none"
        and cfg["architecture"]["correction"] == "surviving",
        "changed linear registration",
    )
    return spec


def _verify(recipe, meta):
    expected = config.Recipe(**_registered()["config"])
    check(
        commitment(recipe) == commitment(meta["recipe"]) == commitment(expected.fixed())
        and commitment(meta["config"]) == commitment(asdict(preset(**expected.architecture))),
        "expected the registered S16 recipe and model",
    )


def _workers(spec, identity, side, execution):
    original = _registered()
    check(
        commitment(spec) in (commitment(original), commitment(matrix.extend(original))),
        "expected S16 screen or continuation",
    )
    _verify(identity["recipe"], side)
    _verify(identity["recipe"], identity)
    ranks = execution["workers"]
    check(
        len(ranks) == 8
        and all(
            type(w["rank"]) is int and w["rank"] == i and "mass_audit" not in w
            for i, w in enumerate(ranks)
        ),
        "expected eight S16 workers without a subtraction audit",
    )


def research(private, name):
    if name == NAME:
        return _research(private, name)
    return frozen.research(private, name)


def snapshot(report, meta, releases, *, expected_report, teacher=None):
    target = reports.snapshot
    if report["recipe"]["id"] == NAME:
        _verify(report["recipe"], meta)
        check(
            all("mass_audit" not in p["cost"] for p in report["profiles"]),
            "unexpected S16 subtraction audit",
        )
        target = bind(target, _qualification=_qualification)
    return target(report, meta, releases, expected_report=expected_report, teacher=teacher)


# Keep these copies aligned with ops.report.research and finalist_dev.reports._qualification.
# The source equivalence test admits only the worker checks and the two retrieval guards.
def _research(private, name):
    """Reconcile one completed or development-held research or control worker."""
    from training.config import Recipe, STARTS, STEPS
    from training.execution import rates
    from training.qualification import summarize

    run, spec, receipt = attempt(private, name)
    cfg = Recipe(**spec["config"])
    require(cfg.model in ("research", "controls") and cfg.id == name, "job family")
    step = read(run / "latest.json")["step"]
    side = read(run / f"step-{step:06d}.json")
    identity = read(run / "run.json")
    status = (run / "status").read_text().strip()
    held = status == "held at development gate"
    require(
        (held and read(run / "blocked.json")["step"] == side["blocked"] == step)
        or (status == "complete" and step == cfg.steps),
        "unfinished training",
    )
    require(
        identity["recipe"] == side["recipe"] == cfg.fixed()
        and identity["release_sha256"] == side["release_sha256"] == receipt["release"]
        and all(
            side[k] == v
            for k, v in identity.items()
            if k not in ("requested", "params", "trainable", "teacher_params")
        ),
        "source or recipe mismatch",
    )
    events = [json.loads(x) for x in (run / "cost.jsonl").read_text().splitlines()]
    require(events[-1]["event"] == "exit", "no cost terminator")
    roll = rollup(run, step)
    require(roll["checkpoint"] == read(run / "latest.json")["sha256"], "commit pointer")
    rows = history(run, step)
    profiles = []
    for stage, start in enumerate(STARTS):
        if step < start:
            break
        n = STEPS[start - 1][1]
        require(step >= start + 119, "partial profile")
        replay = read(run / f"replay-{n}.json")
        measured = run / f"execution-{n}.json"
        require(
            replay == side["replays"][str(stage)]
            and replay["execution_sha256"] == digest(measured)
            and replay["step"] == start + 1
            and len(replay["checks"]) == 8
            and all(x["values"] > 0 and math.isfinite(x["max_abs"]) for x in replay["checks"]),
            "replay record mismatch",
        )
        restored = {e["step"] for e in events if e["event"] == "restored"}
        require({start, start + 1} <= restored, "restore missing")
        prof = summarize(rows[start - 1 : start + 119], stage)
        require(prof == read(run / f"profile-{n}.json"), "profile changed")
        execution = read(measured)
        cost = rates(execution, prof)
        mass = [w.get("mass_audit") for w in execution["workers"]]
        _workers(spec, identity, side, execution)
        if (
            cfg.architecture["retrieval"] != "none"
            and cfg.model == "research"
            and cfg.architecture.get("correction", "surviving")
            in (
                "subtract",
                "surviving",
            )
        ):
            require(all(mass), "no subtraction measurement")
        if any(mass):
            require(
                len(mass) == 8
                and all(x and x["coordinates"] > 0 and x["eps_multiple"] == 16 for x in mass),
                "incomplete mass sample",
            )
            cost["mass_audit"] = {
                k: sum(x[k] for x in mass)
                for k in ("coordinates", "nonfinite", "nonpositive", "flagged")
            }
        require(
            rates(execution, prof) == read(run / f"cost-profile-{n}.json") and cost["world"] == 8,
            "execution changed",
        )
        profiles.append(
            dict(
                profile=prof,
                replay=replay,
                cost=cost,
                telemetry=steady(private, name, events, prof),
            )
        )
    roll.update(
        split="development",
        receipt=receipt,
        trainer_gpu_hours=events[-1]["hours"],
        profiles=profiles,
        status=status,
        recipe=cfg.fixed(),
        params=identity["params"],
        trainable=identity["trainable"],
        teacher_params=identity["teacher_params"],
    )
    return roll


def _qualification(profile, recipe):
    p, replay = profile["profile"], profile["replay"]
    check(
        p["stage"] == 0
        and p["width"] == 16384
        and p["warmup"] == 20
        and p["measured"] == 100
        and p["first"] == 21
        and p["last"] == 120
        and clocks.positive(p["training_throughput"])
        and 0 < p["peak_board_fraction"] < 1
        and profile["cost"]["world"] == 8
        and replay["step"] == 2
        and is_hash(replay["execution_sha256"])
        and len(replay["checks"]) == 8
        and all(x["values"] > 0 and math.isfinite(x["max_abs"]) for x in replay["checks"]),
        "unverified screen qualification",
    )
    mass = profile["cost"].get("mass_audit")
    if (
        recipe["architecture"]["retrieval"] != "none"
        and recipe["model"] == "research"
        and recipe["architecture"]["correction"]
        in (
            "subtract",
            "surviving",
        )
    ):
        check(mass is not None and mass["coordinates"] > 0, "missing subtraction audit")
    return p["peak_board_fraction"] < 0.968 and (
        mass is None or all(mass[k] == 0 for k in ("nonfinite", "flagged"))
    )


if __name__ == "__main__":
    # Preserve the original CLI and exclusive report publication.
    bind(frozen.main, research=research)()
