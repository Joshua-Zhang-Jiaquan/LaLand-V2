"""One admitted generated component comparison. Standard library until release check."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from time import time_ns
from types import SimpleNamespace


def _prior():
    p = Path(__file__).resolve().parents[1]/"stable_device/entry.py"
    if (p.resolve(strict=True) != p or sha256(p.read_bytes()).hexdigest() !=
            "01b791687ace441ab6f530693b3f9971553a359fd2abcaf3895bc5a236712e30"):
        raise ValueError("changed strict worker")
    return SimpleNamespace(**runpy.run_path(str(p)))


strict = _prior()
base, bind = strict.base, strict.bind
canonical, pin, raw, record, require = base.canonical, base.pin, base.raw, base.record, base.require
ARMS, VERIFY = base.ARMS, base.VERIFY
RID = "units-d2-131k-s42"
DESIGN = "259814e75489360c6d3d1ce630b650797182a42d86a7fe222d7c2be155bf6dea"
PREVIOUS = ("2fda41e256e38e492b7b7de21c76421c1a1e4eb7ceb329e5cc306477149da156",
            "dbb8028d684959a79e856f5ecdefdc6db06e380eff256d7dc6524b9ba67dfcb6")
TICKET = "6dab129f07b5dcc80d64bbf4a6fd8ca3ac1be8f260ce919c95acca886305dd20"
THRESHOLD = 131558
MODULES = strict.MODULES + (
    "unit_device/entry.py", "unit_device/rank.py", "unit_device/bundle.py",
    "decoder_unit/__init__.py", "decoder_unit/unit.py", "decoder_unit/check.py",
    "decoder_unit/measure.py", "decoder_unit/validate.py",
    "vocab_unit/__init__.py", "vocab_unit/workspace.py", "vocab_unit/design.json",
    "vocab_unit/exercise.py", "vocab_unit/validate.py", "unit_summary/__init__.py",
)


def spec():
    return dict(id=RID, phase="diagnose", kind="generated", minutes=30, arm="D2",
                mode="state_device", seed=42, training=False, approved=False, credit_hours=0,
                world=8, priority=4, width=131072, segment=4096, pairs_per_rank=[4, 16]*4,
                branches=["decoder", "vocabulary"]*4, policy="strict-d2-v1",
                workspace=strict.WORKSPACE, protocol=DESIGN, ceiling=THRESHOLD,
                decoder="291518b481de77114638d36e82ea2408120161d10cd3428a6d669112df5b0bb5",
                vocabulary="9da6048302d3196597acf4dd8e8e7762b92fcdd29f1158ab34fb617b1e5dd313")


def check_review(item):
    require(type(item) is dict and item.get("version") == "units-d2-v1", "wrong unit review")
    row = dict(item, version="generated-d2-v1")
    prior = row.pop("prior", None)
    require(type(prior) is dict and prior.keys() == strict.FAILED.keys()
            and all(map(pin, prior.values())) and len(set(prior.values())) == 4
            and prior["ticket"] == TICKET and not set(prior.values()) & set(strict.FAILED.values()),
            "invalid timing prerequisite")
    base.check_review(row)


def root_for(pilot):
    return pilot.parent / "icml2027" / RID


def prior_for(pilot):
    return strict.root_for(pilot, True) / "ledger" / strict.TIMED / "001"


def live(pilot):
    strict.live(pilot)
    root = root_for(pilot)
    ledger = root / "ledger" / RID
    require(not any(os.path.lexists(p/"pause") for p in (root, ledger, ledger/"001")),
            "paused component diagnostic")


def preflight(work, pilot, ticket, source, *, initial):
    check = bind(base.preflight, RID=RID, live=live, spec=spec, root_for=root_for,
                 D2_MODULES=MODULES, check_review=check_review)
    return check(work, pilot, ticket, source, initial=initial)


def run(work, pilot, ticket, source, start):
    manifest = preflight(work, pilot, ticket, source, initial=True)
    # All module bytes have now been checked.
    sys.path.insert(0, str(source/"experiments/icml2027"))
    from generated_device.bundle import _blob
    from unit_device import bundle

    review, h = _blob(work / "review.json")
    require(h == manifest["review"], "changed unit review")
    prior = bundle.basis(prior_for(pilot), review, manifest)
    cmd = [
        sys.executable, "-B", "-P", "-m", "torch.distributed.run", "--standalone",
        "--nnodes=1", "--nproc-per-node=8", "--max-restarts=0", "--module",
        "unit_device.rank", str(work), str(pilot), ticket,
    ]
    live(pilot)
    record(work / "entered.json", dict(manifest=ticket, started_ns=start))
    status = 1
    try:
        with (work / "worker.log").open("xb") as log:
            bind(base.supervise, launch_environment=strict.environment)(
                cmd, source, log, start, spec()["minutes"])
        live(pilot)
        report, public = bundle.gather(work, ticket, prior, start, time_ns())
        record(work / "report.json", report)
        record(work / "summary.json", public)
        base._remaining(start, spec()["minutes"], 1)
        status = 0
    finally:
        record(work / "exit.json", dict(status=status, entered_ns=start,
                                        ended_ns=time_ns(), manifest=ticket))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("work", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("ticket")
    a = p.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, "use python -IBS")
    require(a.work == root_for(a.pilot)/"ledger"/RID/"001"
            and a.work.resolve(strict=True) == a.work and a.pilot.resolve(strict=True) == a.pilot,
            "wrong private location")
    source = Path(__file__).resolve().parents[3]
    flags = os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR
    with os.fdopen(os.open(a.work.parent/"worker.lock", flags, 0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.work, a.pilot, a.ticket, source, time_ns())


if __name__ == "__main__":
    main()
