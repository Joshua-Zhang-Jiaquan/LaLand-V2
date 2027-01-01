"""One reviewed integrated diagnostic on an allocated node. No scheduler client."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from time import time_ns
from types import SimpleNamespace


def _parent():
    source = Path(__file__).resolve().parents[1] / "unit_device/entry.py"
    if (source.resolve(strict=True) != source or sha256(source.read_bytes()).hexdigest() !=
            "1c23d7f910409e55d70d3b73257b6a0747bbda05cfd9e2c40d246b4115e775a6"):
        raise ValueError("changed unit comparison prerequisite")
    return SimpleNamespace(**runpy.run_path(str(source)))


units = _parent()
strict, base, bind = units.strict, units.base, units.bind
pin, raw, canonical, record, require = base.pin, base.raw, base.canonical, base.record, base.require
VERIFY, ARMS, running = base.VERIFY, base.ARMS, base.running
WORKSPACE, ROW_LIST, environment = strict.WORKSPACE, strict.ROW_LIST, strict.environment
RID = "graph-d2-131k-s42"
TIMED = "graph-rate-d2-131k-s42"
DESIGN = "3094093040758f2ce3426694d96f12f68c25712cf805ea455dfbe17fd04c3b03"
PREVIOUS = ("b0915164e9f07bf4f9c398c9af7530c393b5552a26224496c8267f1c5e111fd4",
            "1f4106acf5b4798be50d7d2db28fb281c88dae644fee764ef29df229e5ab052e")
UNIT = {
    "ticket": "5344d571f1a94e33c1705605971c85d9ed4681e5efce8beda87bac1573ef89a8",
    "report": "8261b260b52dc78dfe6beb8fab6cf1d58af5fd9b5af96ec1ec5c47a448d33089",
    "receipt": "7554742caa9e7a1418ba8d3b6ee1c388fb8b8aa614dd03f7e1da93118c811e69",
    "closure": "dea64675b3567d6f523ce3050847b6e5d0564c18f9cee8958c6e10b4138beee4",
}
PRIOR_STRICT = "b239561a99c4fcfb17ff12f3b3fa03895baecae236aee4c008f85041d087964a"
MODULES = units.MODULES + (
    "decoder_replay/__init__.py", "replay_row/__init__.py", "replay_six/__init__.py",
    "replay_rate/__init__.py", "graph_device/entry.py", "graph_device/rank.py",
    "graph_device/bundle.py", "decoder_layout/model.py", "decoder_graph/body.py",
)


def spec(rate=False):
    require(type(rate) is bool, "unknown study")
    return dict(strict.spec(rate), id=TIMED if rate else RID, protocol=DESIGN,
                adapter="replay_row", control="state_device", component=UNIT["receipt"],
                mirror="b1c5ba81b96b8ff852838c68bdb081e80cfc90f64fbc768760e5f6e3d561c3d1",
                per_rank=dict(rows=2, initial=64, reused=64, backward=64))


def check_review(item, rate=False):
    name = "graph-rate-d2-v1" if rate else "graph-d2-v1"
    require(type(rate) is bool and type(item) is dict and item.get("version") == name,
            "wrong replay review")
    row = dict(item, version="generated-d2-v1")
    prior = row.pop("prior", None)
    require(type(prior) is dict and prior.keys() == UNIT.keys()
            and all(map(pin, prior.values())) and len(set(prior.values())) == 4
            and (not set(prior.values()) & set(UNIT.values()) if rate else prior == UNIT),
            "wrong prerequisite")
    base.check_review(row)


def root_for(pilot, rate=False):
    return pilot.parent / "icml2027" / (TIMED if rate else RID)


def prior_for(pilot, rate=False):
    return (root_for(pilot) / "ledger" / RID / "001" if rate else
            units.root_for(pilot) / "ledger" / units.RID / "001")


def live(pilot):
    units.live(pilot)
    for flag in (False, True):
        root = root_for(pilot, flag)
        ledger = root / "ledger" / root.name
        require(not any(os.path.lexists(p / "pause") for p in (root, ledger, ledger / "001")),
                "paused decoder replay study")


def choice(work, pilot):
    rate = work == root_for(pilot, True) / "ledger" / TIMED / "001"
    require(rate or work == root_for(pilot) / "ledger" / RID / "001", "wrong worker")
    return rate


def preflight(work, pilot, ticket, source, *, initial):
    rate = choice(work, pilot)
    check = bind(base.preflight, RID=TIMED if rate else RID, live=live, spec=lambda: spec(rate),
                 root_for=lambda p: root_for(p, rate), D2_MODULES=MODULES,
                 check_review=lambda x: check_review(x, rate))
    meta = check(work, pilot, ticket, source, initial=initial)
    code = source / "experiments/icml2027"
    require(raw(code / "sustained_protocol/rows.json") == ROW_LIST, "changed timing data")
    if initial:
        # All package bytes have now been verified by the standard library helper.
        sys.path.insert(0, str(code))
        try:
            from generated_device.bundle import _blob
            from graph_device.bundle import basis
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
            "graph_device.rank", str(a.work), str(a.pilot), a.ticket,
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
            status = 0
        finally:
            record(a.work / "exit.json", dict(status=status, entered_ns=start,
                                             ended_ns=time_ns(), manifest=a.ticket))


if __name__ == "__main__":
    main()
