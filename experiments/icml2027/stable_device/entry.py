"""One previously admitted foreground job. No scheduler or training state."""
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
    # No project import is allowed before validating the release inventory.
    p = Path(__file__).resolve().parents[1] / "generated_device/entry.py"
    if (p.resolve(strict=True) != p or sha256(p.read_bytes()).hexdigest() !=
            "9e509b2a4036ed074a47866cae62fbf7fcfcdff10ee760447c2680610cf9ad3a"):
        raise ValueError("changed numerical helper")
    return SimpleNamespace(**runpy.run_path(str(p)))


base = _base()
pin, raw, canonical, record, require = base.pin, base.raw, base.canonical, base.record, base.require
VERIFY, ARMS, running = base.VERIFY, base.ARMS, base.running
RID = "stable-d2-131k-s42"
TIMED = "stable-rate-d2-131k-s42"
WORKSPACE = ":4096:8"
DESIGN = "175c6753f6fea74f720b9eaad90403e91ba3e8f88d4934e0d1e60e5953e08d7b"
ROW_LIST = "6b24287f022221e66301ad0cf9dae956a50eab6fa850718d6ff7fed972001a72"
FAILED = {
    "ticket": "f52ee0e39c3aaaf2429bfd91310d69e4ef5f4d4bd64917026aa9d42de6ccb9bb",
    "receipt": "3869c9e1c621377b7a70ed9e06c73a5ff26dd20d78dc8e77dfb39bb8e9779f88",
    "closure": "efcd7068fc3ca342c954485d7a4010dd8721819c88f22d8beab94a5cc89e855e",
    "report": "8ee40f6d17822f2d0fbdfbe75ce344e90daa17ae9ed206d6d73b5593bc1dc5da",
}
PREVIOUS = ("df1341e0f6b30ebbd8de130a9ef6bc514716df10aeac73b8cfdd3027cb9f85ec",
            "18ff2c2a891922ab54b160aa575689578784c3f793d913fdb3e0db5149635ce9")
MODULES = base.D2_MODULES + (
    "stable_device/entry.py", "stable_device/rank.py", "stable_device/bundle.py",
    "stable_device/diagnose.py", "stable_device/settings.py", "stable_device/checks.py",
    "isolated_vjp/__init__.py", "isolated_vjp/metrics.py",
    "witness_detail/__init__.py", "witness_detail/_stream.py",
    "generated_device/bundle.py", "sustained_protocol/bundle.py", "sustained_protocol/rows.json",
    "sustained_protocol/__init__.py", "sustained_rate/__init__.py", "sustained_rate/phases.py",
    "sustained_step/__init__.py", "sustained_step/engine.py", "sustained_step/sections.py",
)


def spec(rate=False):
    require(type(rate) is bool, "unknown study")
    common = dict(policy="strict-d2-v1", workspace=WORKSPACE, protocol=DESIGN)
    if not rate:
        return dict(base.spec(), id=RID, **common)
    return dict(id=TIMED, phase="diagnose", kind="generated", minutes=120,
                arm="D2", mode="state_device", seed=42, teacher="fresh",
                training=False, credit_hours=0, approved=False, world=8, priority=4,
                width=131072, first=10883, last=11002, warmup=20, measured=100,
                data=ROW_LIST, event_warmups=list(range(9, 17)), **common)


def check_review(item, rate=False):
    kind = "stable-rate-d2-v1" if rate else "stable-d2-v1"
    require(type(rate) is bool and type(item) is dict and item.get("version") == kind,
            "wrong stable review")
    row = dict(item, version="generated-d2-v1")
    prior = row.pop("prior", None)
    require(type(prior) is dict and prior.keys() == FAILED.keys()
            and all(map(pin, prior.values())) and len(set(prior.values())) == 4
            and (not set(prior.values()).intersection(FAILED.values()) if rate else prior == FAILED),
            "invalid prerequisite")
    base.check_review(row)


def root_for(pilot, rate=False):
    return pilot.parent / "icml2027" / (TIMED if rate else RID)


def prior_for(pilot, rate=False):
    return (root_for(pilot) / "ledger" / RID / "001" if rate else
            base.root_for(pilot) / "ledger" / base.RID / "001")


def live(pilot):
    base.live(pilot)
    for flag in (False, True):
        root = root_for(pilot, flag)
        ledger = root / "ledger" / root.name
        require(not any(os.path.lexists(p / "pause") for p in (root, ledger, ledger / "001")),
                "paused stable diagnostic")


def choice(work, pilot):
    rate = work == root_for(pilot, True) / "ledger" / TIMED / "001"
    require(rate or work == root_for(pilot) / "ledger" / RID / "001", "wrong worker")
    return rate


def bind(f, **replace):
    """Isolate collaborators of a frozen function. Never modify a shared module."""
    require(not f.__closure__ and replace.keys() <= f.__globals__.keys()
            and replace.keys() <= set(f.__code__.co_names), "changed helper contract")
    result = FunctionType(f.__code__, {**f.__globals__, **replace}, f.__name__, f.__defaults__)
    result.__kwdefaults__ = f.__kwdefaults__
    return result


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
            from stable_device.bundle import basis
            review, h = _blob(work / "review.json")
            require(h == meta["review"], "changed review")
            basis(prior_for(pilot, rate), review, meta, rate=rate)
        finally:
            sys.path.pop(0)
    return meta


def environment(source):
    clean = base.launch_environment(source)
    for key in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE",
                "CUDNN_DETERMINISTIC", "PYTORCH_CUDA_MATMUL_ALLOW_TF32"):
        clean.pop(key, None)
    clean["CUBLAS_WORKSPACE_CONFIG"] = WORKSPACE
    return clean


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
            "stable_device.rank", str(a.work), str(a.pilot), a.ticket,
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
