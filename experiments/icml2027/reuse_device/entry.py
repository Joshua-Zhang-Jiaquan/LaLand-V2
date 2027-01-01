"""Entry point for one admitted conversion cost study. No scheduler access."""
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from time import time_ns
from types import SimpleNamespace


def _parent():
    p = Path(__file__).resolve().parents[1] / "graph_device/entry.py"
    if (p.resolve(strict=True) != p or sha256(p.read_bytes()).hexdigest() !=
            "ce8d91eb31115cf3ad9f9f6528179a623ea3c63679a616cd8842a559120f1fd9"):
        raise ValueError("changed replay device prerequisite")
    return SimpleNamespace(**runpy.run_path(str(p)))


graph = _parent()
base, strict, bind = graph.base, graph.strict, graph.bind
canonical, pin, raw, record, require = base.canonical, base.pin, base.raw, base.record, base.require
ARMS, VERIFY = base.ARMS, base.VERIFY
RID = "reuse-d2-131k-s42"
DESIGN = "f5b5151953656bd5df2766f9ba52743adcedf81e5173f880aceabc3101cb9135"
PREVIOUS = ("809135c5881443079572eaeccd2aebc1d3680bea9f1f3d1810263b25342723bf",
            "1afb7869a4247c5c83d68fddf7391e2d1c3429bb8d770693a1689466db35046b")
PRIOR = {
    "ticket": "b7028634d3d4921b500efa3598de780e941ff58ecab2d73d0462cdc2046cbd6a",
    "report": "88ab204ee26d38ac5e361a989773d7efa45ec6fc301cfe107cf39d69a1e6ccbf",
    "receipt": "d121e8f3f294bae649d46514cef5eb0dce51b1c45b1985adad4f38c9c1101adc",
    "closure": "f43486aef6a686b22f440e2f0ef79275743ff567aa9b68f17f9383167ffef9b5",
}
THRESHOLD = 169454
MODULES = graph.MODULES + (
    "teacher_cast/__init__.py", "teacher_replay/__init__.py", "decoder_refresh/__init__.py",
    "encoder_unit/__init__.py", "encoder_unit/exercise.py", "encoder_unit/validate.py",
    "refresh_unit/__init__.py", "refresh_unit/_study.py", "refresh_unit/validate.py",
    "unit_device/__init__.py", "reuse_device/entry.py", "reuse_device/rank.py",
    "reuse_device/bundle.py", "reuse_summary/__init__.py",
)


def spec():
    return dict(id=RID, phase="diagnose", kind="generated", minutes=20, arm="D2",
                mode="state_device", seed=42, training=False, approved=False, credit_hours=0,
                world=8, priority=4, width=131072, segment=4096, windows=4,
                branches=["encoder", "refresh"]*4, policy="strict-d2-v1",
                workspace=strict.WORKSPACE, protocol=DESIGN, ceiling=THRESHOLD,
                encoder="31efd36c04198fea8eaa1c25963e4fee87ec19afe03a0eff44f68b2ced0fecfa",
                refresh="0f7a73ce74e41d3aeeeb3db8639141b136671f1f5fb0dbda87382dce8d925583")


def check_review(item):
    require(type(item) is dict and item.get("version") == "reuse-d2-v1", "wrong reuse review")
    row = dict(item, version="generated-d2-v1")
    require(row.pop("prior", None) == PRIOR, "wrong integrated timing or billing")
    base.check_review(row)


def root_for(pilot):
    return pilot.parent / "icml2027" / RID


def prior_for(pilot):
    return graph.root_for(pilot, True) / "ledger" / graph.TIMED / "001"


def live(pilot):
    graph.live(pilot)
    root = root_for(pilot)
    ledger = root / "ledger" / RID
    require(not any(os.path.lexists(p/"pause") for p in (root, ledger, ledger/"001")),
            "paused conversion cost study")


def preflight(work, pilot, ticket, source, *, initial):
    check = bind(base.preflight, RID=RID, live=live, spec=spec, root_for=root_for,
                 D2_MODULES=MODULES, check_review=check_review)
    return check(work, pilot, ticket, source, initial=initial)


def remaining(start_ns, minutes, margin):
    """Keep the framework, rank and final write within the single 20-minute booking."""
    now = time_ns()
    require(type(start_ns) is int and 0 < start_ns <= now
            and type(minutes) is int and minutes == spec()["minutes"]
            and type(margin) is int and margin in (120, 75, 1), "invalid study clock")
    left_ns = (60*minutes - margin) * 10**9 - (now - start_ns)
    require(left_ns > 0, "study window elapsed")
    return left_ns / 1e9


arm_rank = bind(base.arm_rank, _remaining=remaining)
supervise = bind(base.supervise, _remaining=remaining, launch_environment=strict.environment)


def run(work, pilot, ticket, source, start):
    manifest = preflight(work, pilot, ticket, source, initial=True)
    # All module bytes have now been checked.
    sys.path.insert(0, str(source/"experiments/icml2027"))
    from generated_device.bundle import _blob
    from reuse_device import bundle

    review, h = _blob(work / "review.json")
    require(h == manifest["review"], "changed reuse review")
    prior = bundle.basis(prior_for(pilot), review, manifest)
    cmd = [
        sys.executable, "-B", "-P", "-m", "torch.distributed.run", "--standalone",
        "--nnodes=1", "--nproc-per-node=8", "--max-restarts=0", "--module",
        "reuse_device.rank", str(work), str(pilot), ticket,
    ]
    live(pilot)
    record(work / "entered.json", dict(manifest=ticket, started_ns=start))
    status = 1
    try:
        with (work / "worker.log").open("xb") as log:
            supervise(cmd, source, log, start, spec()["minutes"])
        live(pilot)
        report, public = bundle.gather(work, ticket, prior, start, time_ns())
        record(work / "report.json", report)
        record(work / "summary.json", public)
        remaining(start, spec()["minutes"], 1)
        status = 0
    finally:
        record(work / "exit.json", dict(status=status, entered_ns=start,
                                        ended_ns=time_ns(), manifest=ticket))


main = bind(graph.units.main, root_for=root_for, RID=RID, run=run)


if __name__ == "__main__":
    main()
