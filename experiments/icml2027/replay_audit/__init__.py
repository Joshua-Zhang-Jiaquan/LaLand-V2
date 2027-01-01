"""Disposable, exact D2 decoder replay check on two local CPU workers."""

from hashlib import sha256
import json
import os
from types import CodeType, SimpleNamespace

from stable_device.entry import WORKSPACE, base, bind, require

PER_UPDATE = dict(rows=2, initial=8, reused=8, backward=8)


def _snapshot(session):
    now = session.counts()
    require(
        type(now) is dict and now.keys() == PER_UPDATE.keys()
        and all(type(v) is int and v >= 0 for v in now.values()),
        "invalid decoder counters",
    )
    return now.copy()


def _adapt(trajectory, session_type, after):
    """Use the same student constructor in both arms. Bind only private function copies."""
    histories = []
    builds = []
    plan = [(False, False), (False, True), (True, False), (True, True)]

    def build(device, candidate, directory=None):
        builds.append((candidate, directory is not None))
        require(
            device.type == "cpu" and type(candidate) is bool
            and builds == plan[:len(builds)],
            "unexpected build order",
        )
        machine = trajectory.build(device, True, directory)
        require(machine.candidate is True, "expected state_device on both paths")
        machine._audit = session_type(machine.ddp.module) if candidate else None
        if candidate:
            histories.append([_snapshot(machine._audit)])
        return machine

    def update(machine, *args, **kwargs):
        session = machine._audit
        if session is None:
            return trajectory._update(machine, *args, **kwargs)
        history = histories[-1]
        require(_snapshot(session) == history[-1], "decoder activity outside an update")
        with session.active():
            result = trajectory._update(machine, *args, **kwargs)
        history.append(_snapshot(session))
        after(machine, result[0])
        return result

    run_six = bind(trajectory._run, build=build)
    # Only the nested one() looks up _update. Its globals are the private copy above.
    nested = [c for c in run_six.__code__.co_consts if type(c) is CodeType and c.co_name == "one"]
    require(
        len(nested) == 1 and "_update" in nested[0].co_names
        and run_six.__globals__ is not trajectory._run.__globals__
        and run_six.__globals__.get("_update") is trajectory._update,
        "changed nested update binding",
    )
    run_six.__globals__["_update"] = update
    return bind(trajectory.run, _run=run_six), histories


def _verify_counts(histories):
    expected = [
        [{k: n * v for k, v in PER_UPDATE.items()} for n in group]
        for group in ((0, 1, 2), (0, 1))
    ]
    require(
        histories == expected
        and all(type(v) is int for group in histories for row in group for v in row.values()),
        "missing decoder calls, stale session or wrong restore",
    )


def _encode(report):
    return (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _summary(payload):
    report = payload.copy()
    _verify_counts(report.pop("replay_counters", None))
    require(
        report["exact"] is True and report["passed"] is True and report["instrumented"] == []
        and len(report["comparisons"]) == 5
        and all(x["exact"] is True and x["passed"] is True for x in report["comparisons"].values()),
        "CPU witness must be byte exact on all five comparisons",
    )
    fingerprint = sha256(_encode(report)).hexdigest()
    require(fingerprint == base.DRIVERS[1], f"unexpected generated CPU witness {fingerprint}")
    return dict(
        version="replay-audit-v1", synthetic=True, approved=False, credit_hours=0,
        backend="gloo", world=2, arm="D2", seed=42, width=256, batch=4,
        baseline="state_device", candidate="state_device+replay_row", torch=report["torch"],
        steps=[10883, 10884], restart=10884, exact=True, comparisons=5,
        witness_sha256=fingerprint,
        per_rank_per_integrated_update=PER_UPDATE.copy(),
        integrated_updates_including_restart=3,
        objectives=[report["updates"][key]["metrics"]["objective"] for key in ("n1", "n2")],
    )


def launch():
    """Reuse the Gloo supervisor, changing only the rank import and child workspace."""
    from generated_step import local

    line = "from generated_step.driver import _rank"
    require(local.START.count(line) == 1, "changed Gloo launcher")
    start = local.START.replace(line, "from replay_audit.rank import _rank")
    env = SimpleNamespace(environ=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=WORKSPACE))
    raw = bind(local.launch, START=start, os=env)("witness")
    return _encode(_summary(json.loads(raw)))
