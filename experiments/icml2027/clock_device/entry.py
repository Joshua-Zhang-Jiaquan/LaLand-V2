"""Isolated launcher for an admitted full update or later timing measurement."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from time import time_ns
from types import SimpleNamespace


def _previous():
    p = Path(__file__).resolve().parents[1] / "combined_device/entry.py"
    if (p.resolve(strict=True) != p or sha256(p.read_bytes()).hexdigest() !=
            "f40ec82df4e27136713b658182cbd2d702c54844b3a9b9f3f79bea5f7a515019"):
        raise ValueError("changed combined prerequisite")
    return SimpleNamespace(**runpy.run_path(str(p)))


combined = _previous()
graph, base, bind = combined.graph, combined.base, combined.bind
strict = graph.strict
pin, raw, canonical, record, require = base.pin, base.raw, base.canonical, base.record, base.require
VERIFY, ARMS, running = base.VERIFY, base.ARMS, base.running
WORKSPACE, ROW_LIST, environment = strict.WORKSPACE, strict.ROW_LIST, strict.environment
RID = "clock-d2-131k-s42"
TIMED = "clock-rate-d2-131k-s42"
DESIGN = "8ceaf703e6868aa37372fe24dce26d7f1ab8b7a7fb8af9c04284f3634618f748"
MIRROR = "4283c934d1134db8fda21c64a10466d57c9c34313ed8a3efaf81915659ef4436"
PREVIOUS = ("57eb1f583749bc41bc3473c53a24efee415e05254ea441c1ff392356e2b083db",
            "11e877082de7acf160e4d746c0584b2d18978a9e13843b5c61925ef8f0d6f045")
PRIOR_STRICT = "e49cc827b4c166f5938ef56f50916cc9e221733e237c2b05becb6186a9122e9c"
# Fill only from authenticated prior receipts before cutting a new release.
PRIOR_TIMING = "c971876e95131864a8a677ca62dd0028de5ea8ff0ef44769c943669c12b9681e"
COMBINED_MS = 428000
COMBINED_RATE_MS = 1673000
UNIT = {
    "ticket": "a834bf3c58b801cb5b45e68a6ab9824637ccbd5c2d6db3fce16ffc8b31871a28",
    "report": PRIOR_TIMING,
    "receipt": "d17dbada33c0a42803ecf0d2144b575dbcbacae6854b8db54a834185f6dd0e41",
    "closure": "207f6800a4c9982070487d83814c690a4f6ccaa0226ba52538a49c94a467a172",
}
MODULES = combined.MODULES + (
    "row_clock/__init__.py", "clock_updates/__init__.py", "clock_updates/counts.py",
    "clock_updates/cpu.json", "clock_device/__init__.py", "clock_device/entry.py",
    "clock_device/rank.py", "clock_device/bundle.py",
)


def configured():
    """The prior invoices and pins are release constants. No environment override."""
    require(type(UNIT) is dict and UNIT.keys() == {"ticket", "report", "receipt", "closure"}
            and UNIT["report"] == PRIOR_TIMING and type(PREVIOUS) is tuple and len(PREVIOUS) == 2,
            "missing combined prerequisite")
    values = (*PREVIOUS, PRIOR_STRICT, *UNIT.values())
    require(all(map(pin, values)) and len(set(values)) == len(values)
            and type(COMBINED_MS) is int and 0 < COMBINED_MS <= 30 * 60000
            and type(COMBINED_RATE_MS) is int and 0 < COMBINED_RATE_MS <= 120 * 60000,
            "unfilled or invalid combined report, receipt, closure or charge")


def spec(rate=False):
    require(type(rate) is bool, "unknown study")
    configured()
    return dict(combined.spec(rate), id=TIMED if rate else RID, protocol=DESIGN,
                adapter="clock_updates", control="reuse_session", component=UNIT["receipt"],
                prior_ms=[COMBINED_MS, COMBINED_RATE_MS], clock_mirror=MIRROR,
                clock_per_rank=dict(forward=128, replay=128, gaussians=128,
                                    clock_builds=4, seed_builds=2))


def check_review(item, rate=False):
    configured()
    name = "clock-rate-d2-v1" if rate else "clock-d2-v1"
    require(type(rate) is bool and type(item) is dict and item.get("version") == name,
            "wrong clock review")
    row = dict(item, version="generated-d2-v1")
    prior = row.pop("prior", None)
    require(type(prior) is dict and prior.keys() == UNIT.keys()
            and all(map(pin, prior.values())) and len(set(prior.values())) == 4
            and (set(prior.values()).isdisjoint((*UNIT.values(), PRIOR_STRICT))
                 if rate else prior == UNIT), "wrong clock prerequisite")
    base.check_review(row)


def root_for(pilot, rate=False):
    return pilot.parent / "icml2027" / (TIMED if rate else RID)


def prior_for(pilot, rate=False):
    return (root_for(pilot) / "ledger" / RID / "001" if rate else
            combined.root_for(pilot, True) / "ledger" / combined.TIMED / "001")


def live(pilot):
    combined.live(pilot)
    for flag in (False, True):
        root = root_for(pilot, flag)
        ledger = root / "ledger" / root.name
        require(not any(os.path.lexists(p / "pause") for p in (root, ledger, ledger / "001")),
                "paused clock study")


choice = bind(graph.choice, root_for=root_for, RID=RID, TIMED=TIMED)


def preflight(work, pilot, ticket, source, *, initial):
    rate = choice(work, pilot)
    check = bind(base.preflight, RID=TIMED if rate else RID, live=live, spec=lambda: spec(rate),
                 root_for=lambda p: root_for(p, rate), D2_MODULES=MODULES,
                 check_review=lambda x: check_review(x, rate))
    meta = check(work, pilot, ticket, source, initial=initial)
    code = source / "experiments/icml2027"
    require(raw(code / "sustained_protocol/rows.json") == ROW_LIST, "changed timing data")
    require(raw(code / "clock_updates/cpu.json") == MIRROR, "changed CPU witness")
    if initial:
        # All package bytes have now been verified by the standard library helper.
        sys.path.insert(0, str(code))
        try:
            from generated_device.bundle import _blob
            from clock_device.bundle import basis
            review, h = _blob(work / "review.json")
            require(h == meta["review"], "changed review")
            basis(prior_for(pilot, rate), review, meta, rate=rate)
        finally:
            sys.path.pop(0)
    return meta


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("work", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("ticket")
    a = p.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
            "use python -IBS")
    configured()
    rate = choice(a.work, a.pilot)
    require(a.work.resolve(strict=True) == a.work, "unexpected folder")
    source = Path(__file__).resolve().parents[3]
    flags = os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR
    with os.fdopen(os.open(a.work.parent / "worker.lock", flags, 0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time_ns()
        preflight(a.work, a.pilot, a.ticket, source, initial=True)
        cmd = [
            sys.executable, "-B", "-P", "-m", "torch.distributed.run", "--standalone",
            "--nnodes=1", "--nproc-per-node=8", "--max-restarts=0", "--module",
            "clock_device.rank", str(a.work), str(a.pilot), a.ticket,
        ]
        status = 1
        try:
            record(a.work / "entered.json", dict(manifest=a.ticket, started_ns=start))
            with (a.work / "worker.log").open("xb") as out:
                bind(base.supervise, launch_environment=environment)(
                    cmd, source, out, start, spec(rate)["minutes"])
            events = ([f"event-{i:03d}" for i in range(1, 121)] if rate
                      else [f"event-{i}" for i in range(1, 7)])
            for name in ["report", "summary", *events]:
                path = a.work / (name + ".json")
                require(path.resolve() == path and path.is_file() and path.stat().st_size > 0,
                        "missing result")
            base._remaining(start, spec(rate)["minutes"], 1)
            status = 0
        finally:
            record(a.work / "exit.json", dict(status=status, entered_ns=start,
                                             ended_ns=time_ns(), manifest=a.ticket))


if __name__ == "__main__":
    main()
