"""Bounded staging between the training node and the private checkpoint store.

Only a single fixed-size frame per direction occupies shared storage. Each worker
gets its own directory and a fresh local scratch root. The original trainer,
manifest, release checks and scheduler receipts are unchanged.
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

SLOT = 8 * 1024 * 1024
BLOCK = SLOT - 5
VERSION = "iterative-v3r3"
LOGS = {"worker.log", "gpu.csv", "monitor.log", "exit"}


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(file, body):
    tmp = file.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(file)


def wait(file, exists=True, timeout=600):
    end = time.monotonic() + timeout
    while file.exists() != exists:
        if time.monotonic() > end:
            raise TimeoutError(file.name)
        time.sleep(0.02)


def allocate(slot):
    check(not slot.is_symlink(), "redirected buffer")
    with slot.open("xb") as f:
        f.write(bytes(SLOT))
        f.flush()
        os.fsync(f.fileno())
    check(slot.stat().st_size == SLOT, "incomplete allocation")


def frame(pipe, body):
    slot = pipe.parent / "slot"
    check(len(body) <= SLOT - 4 and slot.stat().st_size == SLOT, "frame overflow")
    with slot.open("r+b") as f:
        f.write(len(body).to_bytes(4, "big") + body)
        f.flush()
        os.fsync(f.fileno())
    slot.rename(pipe)


def send(pipe, file):
    dig = hashlib.sha256()
    with file.open("rb") as stream:
        while chunk := stream.read(BLOCK):
            wait(pipe, False)
            frame(pipe, b"D" + chunk)
            dig.update(chunk)
    wait(pipe, False)
    frame(pipe, b"S" + dig.hexdigest().encode())
    wait(pipe, False)
    return dig.hexdigest()


def receive(pipe, file):
    dig = hashlib.sha256()
    with file.open("xb") as stream:
        while True:
            wait(pipe)
            with pipe.open("rb") as f:
                size = int.from_bytes(f.read(4), "big")
                check(1 <= size <= SLOT - 4, "invalid frame size")
                part = f.read(size)
                check(len(part) == size, "truncated frame")
            if part.startswith(b"S"):
                check(part[1:] == dig.hexdigest().encode(), "stream checksum")
                stream.flush()
                os.fsync(stream.fileno())
                check(sha(file) == dig.hexdigest(), "destination checksum")
                pipe.rename(pipe.parent / "slot")
                return dig.hexdigest()
            check(part.startswith(b"D") and 1 < len(part) <= BLOCK + 1, "invalid frame")
            stream.write(part[1:])
            dig.update(part[1:])
            pipe.rename(pipe.parent / "slot")


def location(work, pilot):
    rid = work.parent.name
    check(
        re.fullmatch(VERSION + r"-c3-[fh][12bf]-s42", rid) and work.name in ("001", "002", "003"),
        "unexpected run",
    )
    return pilot.parent / "icml2027" / "relay" / rid / work.name


def stage(work, private, pilot, pin):
    check(
        work.resolve() == work
        and work.parents[2] == private
        and sha(work / "manifest.json") == pin,
        "attempt",
    )
    m = read(work / "manifest.json")
    rid = work.parent.name
    root = location(work, pilot)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    check(root.resolve() == root and root.stat().st_mode & 0o077 == 0, "private staging")
    allocate(root / "slot")
    code = private / "release" / m["commit"]
    runner = code / "experiments/icml2027/cycle_three/transfer.py"
    check(sha(runner) == sha(Path(__file__)), "runner changed")
    shutil.copyfile(runner, root / "run.py")
    src = private / "results" / rid
    resume = None
    with tarfile.open(root / "inputs.tgz", "x:gz", compresslevel=2) as t:

        def add(file):
            check(file.resolve() == file and file.is_file(), "redirected input")
            t.add(file, arcname=str(file.relative_to(private)), recursive=False)

        for f in sorted(code.rglob("*")):
            if f.is_file():
                add(f)
        for key in ("manifest", "spec", "config"):
            add(work / (key + ".json"))
        add(private / "locks" / VERSION / (m["iterative_review"] + ".json"))
        if work.name != "001":
            resume = read(src / "latest.json")
            check(
                resume["step"] in (120, 512) and resume["file"] == f"step-{resume['step']:06d}.pt",
                "bad cursor",
            )
            for f in sorted(src.iterdir()):
                if f.suffix in (".json", ".jsonl") or f.name == "status":
                    add(f)
    bundle = sha(root / "inputs.tgz")
    check((root / "inputs.tgz").stat().st_size < 32 * 1024 * 1024, "staging overflow")
    publish(work / "transfer.json", json.dumps(dict(bundle=bundle, resume=resume)).encode())
    args = ["python", "-I", str(root / "run.py"), "worker", str(root), str(pilot), pin, bundle]
    return shlex.join(
        [
            "bash",
            "-c",
            'set -eu; test "$(sha256sum "$1" | cut -d" " -f1)" = "$2"; shift 2; exec "$@"',
            "verify",
            str(root / "run.py"),
            sha(runner),
            *args,
        ]
    )


def worker(root, pilot, pin, bundle):
    check(root.resolve() == root and sha(root / "inputs.tgz") == bundle, "wrong input bundle")
    with tempfile.TemporaryDirectory(prefix="ll-training-") as scratch:
        private = Path(scratch).resolve()
        check(shutil.disk_usage(private).free > 24 * 2**30, "insufficient scratch")
        with tarfile.open(root / "inputs.tgz", "r:gz") as t:
            check(all(x.isfile() for x in t), "non-file input")
            t.extractall(private, filter="data")
        rid = root.parent.name
        work = private / "ledger" / rid / root.name
        check(root == location(work, pilot) and sha(work / "manifest.json") == pin, "manifest")
        m = read(work / "manifest.json")
        out = private / "results" / rid
        publish(root / "ready", pin.encode())
        if work.name != "001":
            cursor = read(out / "latest.json")
            check(
                receive(root / "input", out / cursor["file"]) == cursor["sha256"],
                "restart checksum",
            )
        script = private / "release" / m["commit"] / "experiments/icml2027/cycle_three/worker.sh"
        child = subprocess.Popen(["bash", str(script), str(work), str(private), str(pilot), pin])
        while child.poll() is None:
            log = out / "training.jsonl"
            step = len(log.read_bytes().splitlines()) if log.exists() else 0
            publish(root / "progress", str(step).encode())
            time.sleep(4)
        logs = sorted(f for f in work.iterdir() if f.name in LOGS)
        files = sorted(
            f for f in out.glob("*") if f.suffix in (".json", ".jsonl", ".pt") or f.name == "status"
        )
        if work.name != "001":
            files = [f for f in files if f.name != cursor["file"]]
        if child.returncode:
            files = []
        items = logs + files
        check(all(f.resolve() == f and f.is_file() for f in items), "invalid output")
        publish(
            root / "output.json",
            json.dumps(dict(status=child.returncode, files=[f.name for f in items])).encode(),
        )
        wait(root / "receive")
        for f in items:
            send(root / "output", f)
        wait(root / "stored")
        check((root / "stored").read_text() == pin, "unacknowledged result")
        return child.returncode


def store(work, pilot):
    root = location(work, pilot)
    rid = work.parent.name
    private = work.parents[2]
    check(work.resolve() == work and root.resolve() == root, "redirected work")
    pin = sha(work / "manifest.json")
    data = read(work / "transfer.json")
    check(sha(root / "inputs.tgz") == data["bundle"], "wrong bundle")
    out = private / "results" / rid
    with (work / "transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not (root / "receive").exists(), "already receiving")
        wait(root / "ready", timeout=3600)
        check((root / "ready").read_text() == pin, "wrong node")
        if data["resume"]:
            r = data["resume"]
            check(
                read(out / "latest.json") == r
                and send(root / "input", out / r["file"]) == r["sha256"],
                "invalid restart",
            )
        wait(root / "output.json", timeout=read(work / "spec.json")["minutes"] * 60 + 300)
        items = read(root / "output.json")
        names = items["files"]
        check(
            len(names) == len(set(names))
            and "exit" in names
            and all(
                n in LOGS or n == "status" or re.fullmatch(r"[a-z0-9-]+\.jsonl?|step-\d{6}\.pt", n)
                for n in names
            ),
            "unexpected output inventory",
        )
        target = work / "incoming"
        target.mkdir()
        publish(root / "receive", pin.encode())
        hashes = {}
        for name in names:
            hashes[name] = receive(root / "output", target / name)
        check(int((target / "exit").read_text().split()[0]) == items["status"], "worker exit")
        if not items["status"]:
            cursor = read(target / "latest.json")
            check(
                cursor["step"] == read(work / "config.json")["steps"]
                and hashes[cursor["file"]] == cursor["sha256"]
                and (target / "status").read_text().strip() == "complete",
                "uncommitted endpoint",
            )
            for f in target.glob("*.pt"):
                check(
                    hashes[f.name] == read(f.with_suffix(".json"))["sha256"], "checkpoint checksum"
                )
            out.mkdir(parents=True, exist_ok=bool(data["resume"]))
            for name in sorted(set(names) - LOGS, key=lambda n: n == "latest.json"):
                if name.endswith(".pt"):
                    check(not (out / name).exists(), "checkpoint already present")
                (target / name).replace(out / name)
        for name in LOGS.intersection(names):
            check(not (work / name).exists(), "previous attempt")
            (target / name).replace(work / name)
        publish(work / "transferred.json", json.dumps(hashes, sort_keys=True).encode())
        publish(root / "stored", pin.encode())
        (root / "slot").unlink()
        (root / "inputs.tgz").unlink()
        check(items["status"] == 0, "training failed")
        print(rid, cursor["step"], "verified and stored", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "worker":
        sys.exit(worker(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:]))
    if sys.argv[1] == "store":
        store(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise ValueError("unknown mode")
