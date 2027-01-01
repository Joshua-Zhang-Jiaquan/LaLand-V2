"""Foreground entry for one separately reviewed generated throughput measurement."""

import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from time import time_ns
from types import FunctionType, SimpleNamespace


def _base():
    # The isolated parent needs no project imports. Authenticate the fixed helper
    # before it reads an inventory or changes the environment for the rank group.
    p = Path(__file__).resolve().parents[1] / "generated_device" / "entry.py"
    if p.resolve(strict=True) != p or sha256(p.read_bytes()).hexdigest() != (
        "9e509b2a4036ed074a47866cae62fbf7fcfcdff10ee760447c2680610cf9ad3a"
    ):
        raise ValueError("changed generated worker helper")
    return SimpleNamespace(**runpy.run_path(str(p)))


base = _base()
canonical, pin, raw, require, record = base.canonical, base.pin, base.raw, base.require, base.record
running, ARMS, VERIFY = base.running, base.ARMS, base.VERIFY
RID = "sustained-d2-131k-s42"
STEPS = 120
ROW_LIST = "6b24287f022221e66301ad0cf9dae956a50eab6fa850718d6ff7fed972001a72"
MODULES = base.D2_MODULES + (
    "sustained_rate/__init__.py", "sustained_step/__init__.py", "sustained_step/engine.py",
    "sustained_step/sections.py", "sustained_rate/phases.py",
    "sustained_protocol/__init__.py", "sustained_protocol/entry.py",
    "sustained_protocol/rank.py", "sustained_protocol/rows.json",
    "sustained_protocol/bundle.py", "generated_device/bundle.py",
)


def spec():
    return dict(
        id=RID, phase="diagnose", kind="generated", minutes=120,
        arm="D2", mode="state_device", seed=42, teacher="fresh",
        training=False, credit_hours=0, approved=False, world=8, priority=4,
        width=131072, first=10883, last=11002, warmup=20, measured=100, data=ROW_LIST,
        event_warmups=list(range(9, 17)),
    )


def check_review(item):
    require(type(item) is dict and item.get("version") == "sustained-d2-v1",
            "wrong review type")
    r = dict(item, version="generated-d2-v1")
    prior = r.pop("prior", None)
    require(
        type(prior) is dict and set(prior) == {"ticket", "receipt", "closure", "report"}
        and all(pin(v) for v in prior.values()) and len(set(prior.values())) == 4,
        "missing generated arithmetic receipts",
    )
    base.check_review(r)


def root_for(pilot):
    return pilot.parent / "icml2027" / RID


def arithmetic_for(pilot):
    return base.root_for(pilot) / "ledger" / base.RID / "001"


def live(pilot):
    base.live(pilot)
    path = root_for(pilot)
    ledger = path / "ledger" / RID
    require(
        not any(os.path.lexists(p / "pause") for p in (path, ledger, ledger / "001")),
        "throughput measurement paused",
    )


# Reuse the audited file and directory checks with an experiment-specific
# identity and schema. Never change the globals of the original worker.
def _preflight():
    deps = dict(RID=RID, live=live, spec=spec, root_for=root_for,
                D2_MODULES=MODULES, check_review=check_review)
    f = base.preflight
    require(
        not f.__closure__ and deps.keys() <= set(f.__code__.co_names) & f.__globals__.keys(),
        "incompatible generated preflight",
    )
    return FunctionType(f.__code__, {**f.__globals__, **deps}, f.__name__)


_check = _preflight()


def preflight(work, pilot, ticket, source, *, initial):
    m = _check(work, pilot, ticket, source, initial=initial)
    require(raw(source / "experiments/icml2027/sustained_protocol/rows.json") == ROW_LIST,
            "generated rows changed")
    if initial:
        # The full source inventory has been authenticated by this point.
        sys.path.insert(0, str(source / "experiments/icml2027"))
        try:
            from sustained_protocol.bundle import basis
            from generated_device.bundle import _blob
            r, h = _blob(work / "review.json")
            require(h == m["review"], "changed review")
            basis(arithmetic_for(pilot), r, m)
        finally:
            sys.path.pop(0)
    return m


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("work", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("ticket")
    a = parser.parse_args()
    source = Path(__file__).resolve().parents[3]
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
            "use python -IBS")
    require(a.work == root_for(a.pilot) / "ledger" / RID / "001"
            and a.work.resolve(strict=True) == a.work, "wrong attempt directory")
    flags = os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR
    with os.fdopen(os.open(a.work.parent / "worker.lock", flags, 0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time_ns()
        preflight(a.work, a.pilot, a.ticket, source, initial=True)
        cmd = [
            sys.executable, "-B", "-P", "-m", "torch.distributed.run", "--standalone",
            "--nnodes=1", "--nproc-per-node=8", "--max-restarts=0", "--module",
            "sustained_protocol.rank", str(a.work), str(a.pilot), a.ticket,
        ]
        status = 1
        try:
            record(a.work / "entered.json", dict(manifest=a.ticket, started_ns=start))
            with (a.work / "worker.log").open("xb") as out:
                base.supervise(cmd, source, out, start, spec()["minutes"])
            names = ["report", "summary", *(f"event-{i:03d}" for i in range(1, STEPS+1))]
            for name in names:
                path = a.work / (name + ".json")
                require(path.resolve() == path and path.is_file() and path.stat().st_size > 0,
                        "missing result")
            status = 0
        finally:
            record(a.work / "exit.json", dict(status=status, entered_ns=start,
                                             ended_ns=time_ns(), manifest=a.ticket))


if __name__ == "__main__":
    main()
