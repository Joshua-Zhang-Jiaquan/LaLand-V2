"""One foreground diagnostic on an already admitted node. No scheduler client."""

import argparse
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
from time import time_ns


RID = "generated-d2-131k-s42"
ARMS = ("F1", "F2", "H1", "H2")
VERIFY = "64822d0e677e74ad8194dbf88280a5f3e9fb269708843a8e49902f764545ca5c"
DATA = [
    "47725158446f985f2481a2ca91d0c854615da2d0a557fbe9d62495db1287a035",
    "4338cad279f277835c089fc6f9f768ee08ea51d4bb999e7952a47132b9c27484",
]
DRIVERS = [
    "d89a7a69e67c65325b8eb081bc8c470f219c31f4525fc4e92615c5d1fcb523bd",
    "860bb8750187316c8830a65e2134ea4a5acaaac60cee614d75254c057562c0e8",
    "7fdd5c0ca467269b5e1a0d71c8c6b95d3c813a94ce6d1625e5a7a41c0afc7d68",
]


D2_MODULES = tuple(
    f"generated_device/{name}.py"
    for name in (
        "entry",
        "rank",
        "trajectory",
        "audit",
        "compare",
        "build",
        "capture",
        "machine",
        "telemetry",
        "verify_result",
    )
) + (
    "generated_step/rows.py",
    "state_device/__init__.py",
    "state_loop/model.py",
    "state_loop/recipe.py",
    "state_measure/__init__.py",
    "state_observe/__init__.py",
    "state_trial/update.py",
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def spec():
    return dict(
        id=RID,
        phase="diagnose",
        kind="generated",
        minutes=30,
        arm="D2",
        seed=42,
        teacher="fresh",
        training=False,
        credit_hours=0,
        approved=False,
        world=8,
        priority=4,
        width=131072,
        steps=[10883, 10884, 10884] * 2,
        data=DATA.copy(),
        cpu=DRIVERS.copy(),
    )


def pin(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def root_for(pilot):
    return pilot.parent / "icml2027" / RID


def raw(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def canonical(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def record(path, data):
    """Exactly once. Expose a completed event in the private worker directory."""
    partial = path.with_name(path.name + ".part")
    with partial.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(canonical(data) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.link(partial, path)
    partial.unlink()


def check_review(item):
    require(
        type(item) is dict
        and set(item)
        == {
            "version",
            "billing",
            "trial",
            "closed",
            "qr7",
            "before",
            "account",
            "release",
        }
        and item["version"] == "generated-d2-v1"
        and all(pin(item[k]) for k in ("billing", "trial", "account", "release"))
        and type(item["qr7"]) is int
        and item["qr7"] in range(0, 33, 8)
        and type(item["before"]) is int
        and item["before"] == 0
        and type(item["closed"]) is dict
        and set(item["closed"]) == set(ARMS)
        and all(
            type(x) is dict
            and set(x) == {"checkpoint", "chain", "closure"}
            and all(map(pin, x.values()))
            for x in item["closed"].values()
        )
        and all(
            len({x[k] for x in item["closed"].values()}) == 4
            for k in ("checkpoint", "chain", "closure")
        ),
        "missing terminal allocation witnesses",
    )


def live(pilot):
    root = root_for(pilot)
    runs = root.parent / "round-four"
    ledger = root / "ledger" / RID
    sentinels = (root.parent, root, runs, ledger, ledger / "001")
    hold = pilot.parent / "hl-next16" / "hold"
    require(
        hold.resolve() == hold
        and hold.is_file()
        and not any(os.path.lexists(d / "pause") for d in sentinels),
        "mounted pause or missing standalone hold",
    )


def preflight(work, pilot, ticket, source, *, initial):
    root = root_for(pilot)
    require(
        type(initial) is bool
        and pin(ticket)
        and work == root / "ledger" / RID / "001"
        and work.resolve() == work
        and source.parent == root / "release"
        and source.resolve() == source
        and pin(source.name)
        and pilot.resolve() == pilot,
        "wrong generated attempt",
    )
    live(pilot)
    helper = source / "experiments" / "icml2027" / "state_mount" / "verify.py"
    require(
        helper.resolve() == helper and raw(helper) == VERIFY,
        "changed inventory verifier",
    )
    utility = runpy.run_path(str(helper))
    for folder in (root, root / "ledger", work.parent, work, source):
        utility["directory"](folder, True)
    if initial:
        require(
            {p.name for p in work.iterdir()}
            == {"manifest.json", "spec.json", "review.json"},
            "worker already started or attempt has extra files",
        )

    def read(path, expected, private):
        value = utility["read"](path, expected, private)
        require(
            sha256(canonical(value) + b"\n").hexdigest() == expected,
            "noncanonical worker input",
        )
        return value

    m = read(work / "manifest.json", ticket, True)
    require(
        set(m)
        == {
            "commit",
            "release",
            "name",
            "spec",
            "review",
            "phase",
            "created",
            "before",
            "inputs",
        }
        and m["commit"] == source.name
        and m["name"] == RID + "/001"
        and m["phase"] == "diagnose"
        and m["inputs"] == {}
        and type(m["created"]) is int
        and m["created"] > 0
        and type(m["before"]) is int
        and m["before"] == 0
        and all(pin(m[k]) for k in ("spec", "review", "release")),
        "incorrect manifest",
    )
    cfg = read(work / "spec.json", m["spec"], True)
    require(canonical(cfg) == canonical(spec()), "different generated diagnostic")
    review = read(work / "review.json", m["review"], True)
    check_review(review)
    require(
        review["trial"] == m["spec"] and review["release"] == m["release"],
        "changed review binding",
    )
    if initial:
        utility["inventory"](source, m["release"])
    else:
        require(raw(source / "files.sha256") == m["release"], "changed release list")
    # The generic inventory also accepts releases for earlier experiments.
    # Every caller needs the numerical worker, even on a fresh attempt.
    for name in D2_MODULES:
        member = source / "experiments" / "icml2027" / name
        require(member.resolve() == member and member.is_file(), "missing D2 module")
    return m


def running(work, ticket):
    """Require the matching entered record and a live launcher lock on each rank."""
    receipt = work / "entered.json"
    require(
        not os.path.lexists(work / "exit.json")
        and receipt.resolve() == receipt
        and receipt.is_file(),
        "closed or missing attempt",
    )
    raw_bytes = receipt.read_bytes()
    data = json.loads(raw_bytes)
    require(
        isinstance(data, dict)
        and set(data) == {"manifest", "started_ns"}
        and data["manifest"] == ticket
        and type(data["started_ns"]) is int
        and 0 < data["started_ns"] <= time_ns()
        and raw_bytes == canonical(data) + b"\n",
        "bad launcher receipt",
    )
    name = work.parent / "worker.lock"
    require(name.resolve() == name and name.is_file(), "missing launcher lock")
    with name.open("rb") as descriptor:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return data["started_ns"]
        raise ValueError("launcher lock is free")


def _remaining(start_ns, minutes, margin):
    now = time_ns()
    require(type(start_ns) is int and 0 < start_ns <= now and minutes in (30, 120),
            "invalid diagnostic clock")
    remaining = minutes * 60 - margin - (now - start_ns) / 1e9
    require(remaining > 0, "diagnostic start window elapsed")
    return remaining


def arm_rank(start_ns, minutes):
    """Fail closed in this disposable rank if its elastic parent hangs."""
    remaining = _remaining(start_ns, minutes, 75)
    require(signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
            and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "existing rank timer")
    signal.setitimer(signal.ITIMER_REAL, remaining)


def supervise(cmd, source, log, start_ns, minutes):
    """Bound only this foreground elastic launch. Allow time to stop ranks and seal failure."""
    timeout = _remaining(start_ns, minutes, 120)
    child = subprocess.Popen(
        cmd, cwd=source, env=launch_environment(source), stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        code = child.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # Torchrun propagates TERM to its own local workers. Each rank also has
        # an independent wall timer because elastic can use separate sessions.
        child.terminate()
        try:
            child.wait(timeout=55)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
        raise TimeoutError("diagnostic exceeded foreground time limit") from exc
    require(code == 0, "generated diagnostic failed")


def completed(work):
    names = ["report", "summary"] + [f"event-{k}" for k in range(1, 7)]
    for name in names:
        path = work / (name + ".json")
        require(
            path.resolve() == path and path.is_file() and path.stat().st_size > 0,
            "missing generated result",
        )


def launch_environment(source):
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MASTER_", "PET_", "TORCHELASTIC_", "PYTHON"))
        and k
        not in {
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "GROUP_RANK",
            "LOCAL_WORLD_SIZE",
            "NODE_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "PYTORCH_ALLOC_CONF",
            "PYTORCH_NO_CUDA_MEMORY_CACHING",
        }
    }
    clean.update(
        PYTHONPATH=os.pathsep.join(
            str(source / k)
            for k in ("experiments/icml2027", "experiments/hl-block200", ".")
        ),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        NCCL_DEBUG="WARN",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    return clean


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("ticket")
    a = p.parse_args()
    source = Path(__file__).resolve().parents[3]
    require(
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
        "use the isolated standard-library entry point",
    )
    require(
        a.work == root_for(a.pilot) / "ledger" / RID / "001"
        and a.work.resolve(strict=True) == a.work,
        "unexpected worker folder",
    )
    with os.fdopen(
        os.open(
            a.work.parent / "worker.lock", os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600
        ),
        "r+b",
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time_ns()
        preflight(a.work, a.pilot, a.ticket, source, initial=True)
        cmd = [
            sys.executable,
            "-B",
            "-P",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=8",
            "--max-restarts=0",
            "--module",
            "generated_device.rank",
            str(a.work),
            str(a.pilot),
            a.ticket,
        ]
        status = 1
        try:
            record(a.work / "entered.json", dict(manifest=a.ticket, started_ns=start))
            with (a.work / "worker.log").open("xb") as log:
                supervise(cmd, source, log, start, spec()["minutes"])
            completed(a.work)
            status = 0
        finally:
            record(
                a.work / "exit.json",
                dict(
                    status=status,
                    entered_ns=start,
                    ended_ns=time_ns(),
                    manifest=a.ticket,
                ),
            )


if __name__ == "__main__":
    main()
