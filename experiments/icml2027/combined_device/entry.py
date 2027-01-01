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
    p = Path(__file__).resolve().parents[1] / "reuse_device/entry.py"
    if (p.resolve(strict=True) != p or sha256(p.read_bytes()).hexdigest() !=
            "62e9c620b0aaa5012c8284214c7d9c75ddf88bce577c000a9c6e8b4da36cc50c"):
        raise ValueError("changed component prerequisite")
    return SimpleNamespace(**runpy.run_path(str(p)))


component = _previous()
graph, base, bind = component.graph, component.base, component.bind
strict = graph.strict
pin, raw, canonical, record, require = base.pin, base.raw, base.canonical, base.record, base.require
VERIFY, ARMS, running = base.VERIFY, base.ARMS, base.running
WORKSPACE, ROW_LIST, environment = strict.WORKSPACE, strict.ROW_LIST, strict.environment
RID = "combined-d2-131k-s42"
TIMED = "combined-rate-d2-131k-s42"
DESIGN = "01f257d8145556100d438604117b286eefecf1e1f9b22f0f71276d262a975611"
PREVIOUS = ("33d29fe788f25ac9c9120d9ba7242ffdef811c44a821433c0d5a1a6a458ed59c",
            "ff892eba566fb107cc33bc5df5d612adf78ba4f1560c448180cc3602efef678e")
UNIT = {
    "ticket": "febc56550fe6a65b03ae255190327c04b07d50e944d569ba927fae2da7b64a82",
    "report": "d99f3e1d0273ee8027bea0d74c25a2b743acdf05c794759a8fd8fc8f2b986aa2",
    "receipt": "36f3e5c1cebaf8e0e0dfce6a0de6c541c8806bcc8ef887599195c878e60de036",
    "closure": "0f3d85cd57d712cd7b75ab9e2afe835fd8c76741c2d961d1846c457cce73a801",
}
SUMMARY = "b1d3390e93e672ec6629bf2f434827abd190cd91c8ab819f42d95142b7aaa0e6"
PRIOR_STRICT = "64d4889eff8c0d1f0794b8632dcc66a12aa927010ddce6e9284a1f44c01c1854"
MODULES = component.MODULES + (
    "reuse_session/__init__.py", "reuse_updates/__init__.py",
    "combined_device/entry.py", "combined_device/rank.py", "combined_device/bundle.py",
)


def spec(rate=False):
    require(type(rate) is bool, "unknown study")
    return dict(graph.spec(rate), id=TIMED if rate else RID, protocol=DESIGN,
                adapter="reuse_session", control="replay_row", component=UNIT["receipt"],
                teacher="captured", decoder="refresh", audit_targets=not rate,
                per_rank=dict(rows=2, initial=64, reused=64, backward=64,
                              projections=224, first=2, continuations=62, replays=62))


def check_review(item, rate=False):
    name = "combined-rate-d2-v1" if rate else "combined-d2-v1"
    require(type(rate) is bool and type(item) is dict and item.get("version") == name,
            "wrong combined review")
    row = dict(item, version="generated-d2-v1")
    prior = row.pop("prior", None)
    require(type(prior) is dict and prior.keys() == UNIT.keys()
            and all(map(pin, prior.values())) and len(set(prior.values())) == 4
            and (not set(prior.values()) & set(UNIT.values()) if rate else prior == UNIT),
            "wrong combined prerequisite")
    base.check_review(row)


def root_for(pilot, rate=False):
    return pilot.parent / "icml2027" / (TIMED if rate else RID)


def prior_for(pilot, rate=False):
    return (root_for(pilot) / "ledger" / RID / "001" if rate else
            component.root_for(pilot) / "ledger" / component.RID / "001")


def live(pilot):
    component.live(pilot)
    for flag in (False, True):
        root = root_for(pilot, flag)
        ledger = root / "ledger" / root.name
        require(not any(os.path.lexists(p / "pause") for p in (root, ledger, ledger / "001")),
                "paused combined study")


choice = bind(graph.choice, root_for=root_for, RID=RID, TIMED=TIMED)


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
            from combined_device.bundle import basis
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
            "combined_device.rank", str(a.work), str(a.pilot), a.ticket,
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
