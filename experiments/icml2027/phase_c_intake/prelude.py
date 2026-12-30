"""Read-only finalist launch checks. Staged as verified source inside the attempt manifest.

Only the isolated manifest bootstrap invokes start. No project imports, model loads, writes
or scheduler calls. Exclusive custody is still required through the frozen worker's reads.
"""

import hashlib
import json
import os
import sys
from pathlib import Path


def require(ok, reason):
    if not ok:
        sys.exit("phase C launch refused: " + reason)


def file(path):
    require(path.resolve(strict=True) == path and path.is_file(), "missing or redirected file")
    return path


def sha(path):
    with file(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def unique(fields):
    require(len(dict(fields)) == len(fields), "duplicate field")
    return dict(fields)


def read(path, expected=None):
    item = json.loads(file(path).read_bytes(), object_pairs_hook=unique)
    if expected is not None:
        require(digest(item) == expected, "changed record")
    return item


def worker(private, op):
    # The frozen shell checks files.sha256 again. Verify the shell itself before executing.
    root = private / "release" / op["commit"]
    manifest = root / "files.sha256"
    require(sha(manifest) == op["release"], "changed release")
    allowed = {manifest}
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        path = root / name
        require(path.is_relative_to(root) and sha(path) == expected, "changed worker")
        allowed.add(path)
    shell = root / "experiments/icml2027/ops/worker.sh"
    require(
        shell in allowed
        and all(not p.is_symlink() and (p.is_dir() or p in allowed) for p in root.rglob("*")),
        "release inventory",
    )
    return shell


def inputs(private, pilot, op, manifest, spec):
    launch = op["launcher"]
    require(
        sha(pilot.parent / "runtime/wheels" / launch["wheel"]) == launch["wheel_sha256"],
        "tokenizer wheel",
    )
    inventory = {k: sha(pilot / k / "release.json") for k in launch["packages"]}
    require(digest(inventory) == launch["inventory"], "release receipts")
    teacher = spec.get("teacher")
    expected = {teacher: spec["config"]["teacher_sha256"]} if teacher else {}
    require(manifest["inputs"] == expected, "teacher binding")
    if teacher:
        path = private / teacher
        require(
            path.is_relative_to(private)
            and sha(path) == read(path.with_suffix(".json"))["sha256"] == expected[teacher],
            "teacher",
        )


def history(work, op):
    names = (
        "spec.json",
        "config.json",
        "manifest.json",
        "request.json",
        "receipt.json",
        "closed.json",
        "exit",
    )
    records = [
        {key: sha(work.parent / f"{i:03d}" / key) for key in names}
        for i in range(1, int(work.name))
    ]
    require(digest(records) == op["ledger"], "changed prior attempt")


def restore(folder, pilot, op):
    step = op["step"]
    require(type(step) is int and 512 <= step < 2048, "invalid resume step")
    # All old retained files must still exist. Intake checks every full payload. At launch
    # only the live restore payload needs another multi-GiB read, irrespective of history.
    for key, expected in op["retained"].items():
        if key == str(step):
            continue
        path = file(folder / f"step-{int(key):06d}.pt")
        read(path.with_suffix(".json"), expected)
    path = folder / f"step-{step:06d}.pt"
    payload = sha(path)
    meta = read(path.with_suffix(".json"), op["retained"][str(step)])
    require(payload == meta["sha256"], "changed resume payload")
    require(
        sha(folder / "execution-16384.json") == meta["replays"]["0"]["execution_sha256"],
        "execution record",
    )
    if meta["annotations"] is not None:
        require(
            sha(pilot.parent / "hl-next16/raw/links.jsonl") == meta["annotations"], "annotations"
        )
    require(
        sha(folder / "training.jsonl") == op["training_sha256"]
        and sha(folder / "cost.jsonl") == op["costs_sha256"],
        "training history",
    )
    state = "complete" if step == 512 else "paused at checkpoint"
    require(file(folder / "status").read_text().strip() == state, "restart status")
    cursor = dict(step=step, file=path.name, sha256=meta["sha256"])
    read(folder / "latest.json", digest(cursor))


def check(raw, args):
    work, private, pilot = map(Path, args[:3])
    pin, source = args[3:]
    for path in (work, private, pilot):
        require(path.resolve(strict=True) == path and path.is_dir(), "invalid launch root")
    manifest = json.loads(raw, object_pairs_hook=unique)
    gate = manifest["phase_c"]
    root = private / "locks/phase-c"
    op = read(root / (gate["operation"] + ".json"), gate["operation"])
    active = {k: gate[k] for k in ("version", "approval", "shortlist", "implementation")}
    read(root / "active.json", digest(active))
    require(all(op[k] == v for k, v in active.items()), "changed active approval")
    approved = read(root / (op["approval"] + ".json"), op["approval"])
    name = op["name"]
    require(
        work == private / "ledger" / name / op["attempt"]
        and manifest["name"] == name + "/" + op["attempt"]
        and manifest["commit"] == op["commit"]
        and manifest["release"] == op["release"]
        and source == op["launcher"]["source"]
        and approved["commitment"] == digest(approved["shortlist"]) == op["shortlist"]
        and digest(approved["specs"][name]) == op["spec"],
        "changed approval",
    )
    spec = read(work / "spec.json", op["spec"])
    require(
        sha(work / "spec.json") == manifest["spec"]
        and spec["kind"] == "train"
        and spec["phase"] == manifest["phase"] == "finalist"
        and spec["id"] == name
        and spec["config"]["steps"] == 2048,
        "attempt spec",
    )
    read(work / "config.json", digest(spec["config"]))
    read(pilot / "request-003.json", op["template"])
    history(work, op)
    shell = worker(private, op)
    inputs(private, pilot, op, manifest, spec)
    folder = private / "results" / name
    restore(folder, pilot, op)
    read(folder / "pins.json", digest(op["protect"]))
    file(pilot.parent / "hl-next16/hold")
    for path in (private / "pause", folder / "pause", folder / "blocked.json", work / "exit"):
        require(not path.exists() and not path.is_symlink(), "pause, hold or completed attempt")
    require(
        not (work.parent / "worker.lock").is_symlink()
        and all(not p.is_symlink() for d in (work, folder) for p in d.iterdir())
        and sha(work / "manifest.json") == pin,
        "redirected output or changed manifest",
    )
    return ["bash", str(shell), *args[:4]]


def start(raw, args):
    try:
        argv = check(raw, args)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        sys.exit("phase C launch refused: missing or malformed input")
    os.execvp(argv[0], argv)
