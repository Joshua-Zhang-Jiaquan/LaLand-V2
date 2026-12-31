"""Read-only checks shared with the worker. Standalone use requires only the standard library."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

VERSION = "state-loop"
TEACHER = "results/obj-a1r1-s42/step-000128.pt"
# Raw receipt digest from results/icml2027/screens/teacher-clock.json.
SIDECAR = "ac335c824233735d76f0e307f69e4b24fb03c9c874679cbc8853dc8ea87d0195"
ICML = Path("experiments/icml2027")
FILES = ("manifest.json", "spec.json", "config.json")
ENTRY = (
    "ops/worker.sh",
    "ops/worker.py",
    "state_mount/worker.sh",
    "state_mount/verify.py",
    "state_mount/operator.py",
    "state_loop/worker.py",
    "state_loop/train.py",
    "state_loop/recipe.py",
)


def shared(pilot):
    return pilot.parent / "icml2027" / VERSION


def require(value, why):
    if not value:
        raise ValueError(why)


def directory(path, private=False):
    require(path.resolve() == path and path.is_dir(), "missing or redirected directory")
    if private:
        st = path.stat()
        require(st.st_uid == os.geteuid() and not st.st_mode & 0o077, "nonprivate directory")
    return path


def regular(path, private=False):
    require(path.resolve() == path and path.is_file(), "missing or redirected file")
    if private:
        st = path.stat()
        require(
            st.st_uid == os.geteuid() and not st.st_mode & 0o077 and st.st_nlink == 1,
            "nonprivate file",
        )
    return path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def read(path, pin=None, private=False):
    raw = regular(path, private).read_bytes()
    if pin is not None:
        require(hashlib.sha256(raw).hexdigest() == pin, "wrong file digest")

    def unique(items):
        d = dict(items)
        require(len(d) == len(items), "repeated field")
        return d

    value = json.loads(raw, object_pairs_hook=unique)
    require(type(value) is dict, "record required")
    return value


def active(root, pilot):
    directory(pilot)
    regular(pilot.parent / "hl-next16/hold")
    require(not os.path.lexists(root / "pause"), "paused")


def materials(work, root, pilot, pin, *, mounted):
    require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin), "manifest hash")
    directory(root, True)
    active(root, pilot)
    directory(work, mounted)
    require({p.name for p in work.iterdir()} == set(FILES), "attempt is not fresh")
    m = read(work / "manifest.json", pin, mounted)
    rid, attempt = work.parent.name, work.name
    require(
        work == root / "ledger" / rid / attempt
        and re.fullmatch("state-loop-[pd][12]-s42", rid)
        and re.fullmatch("[0-9]{3}", attempt)
        and attempt != "000"
        and m["name"] == rid + "/" + attempt
        and all(
            re.fullmatch("[0-9a-f]{64}", m[k])
            for k in ("spec", "release", "commit", "iterative_review")
        ),
        "unexpected attempt or release",
    )
    spec = read(work / "spec.json", m["spec"], mounted)
    cfg = read(work / "config.json", private=mounted)
    ticket = root / "locks" / VERSION / (m["iterative_review"] + ".json")
    review = read(ticket, private=mounted)
    require(
        digest(review) == m["iterative_review"]
        and review["version"] == VERSION
        and m["commit"] == review["commit"]
        and m["release"] == review["release"]
        and review["attempts"][rid] == attempt
        and type(review["minutes"][rid]) is int
        and review["minutes"][rid] == spec["minutes"]
        and digest(cfg) == digest(spec["config"]) == review["recipes"][rid]
        and spec["id"] == cfg["id"] == rid
        and m["phase"] == spec["phase"],
        "unreviewed operation",
    )
    require(
        spec["teacher"] == TEACHER
        and cfg["teacher_sha256"] == review["teacher"]
        and m["inputs"] == {TEACHER: review["teacher"]}
        and review["teacher_sidecar"] == SIDECAR,
        "unreviewed teacher",
    )
    return m, spec, review, ticket


def teacher(folder, expected, *, mounted):
    directory(folder, mounted)
    payload = folder / Path(TEACHER).name
    receipt = payload.with_suffix(".json")
    meta = read(receipt, SIDECAR, mounted)
    require(
        meta["sha256"] == expected
        and meta["recipe"]["id"] == Path(TEACHER).parent.name
        and meta["step"] == 128
        and meta["seed"] == 42
        and meta["world"] == 8,
        "wrong teacher receipt",
    )
    regular(payload, mounted)
    if mounted:
        require(set(folder.iterdir()) == {payload, receipt}, "extra teacher material")
        require(sha(payload) == expected, "teacher changed")
    return payload, receipt


def inventory(code, release):
    """Accept only the regular files in an ops.freeze inventory, including the entry points."""
    index = regular(code / "files.sha256")
    require(sha(index) == release, "release digest")
    names = {}
    for row in index.read_text().splitlines():
        checksum, name = row.split("  ")
        require(
            re.fullmatch("[0-9a-f]{64}", checksum)
            and re.fullmatch(
                r"experiments/(icml2027|hl-block200)/[A-Za-z0-9_./-]+\.(py|sh|json)", name
            )
            and name not in names
            and ".." not in Path(name).parts
            and "tests" not in Path(name).parts,
            "unsafe release member",
        )
        names[name] = checksum
    for key in ENTRY:
        require(str(ICML / key) in names, "missing entry point")
    found = set()
    for child in code.rglob("*"):
        require(not child.is_symlink(), "redirected release")
        if child.is_dir() or child == index:
            continue
        name = str(child.relative_to(code))
        require(child.is_file() and name in names, "unlisted release material")
        require(sha(child) == names[name], "release file changed")
        found.add(name)
    require(names.keys() == found, "incomplete release")


def ledger(parent, expected):
    if not os.path.lexists(parent):
        require(not expected, "missing worker ledger")
        return
    children = {p.name for p in directory(parent, True).iterdir()}
    if "worker.lock" in children:
        regular(parent / "worker.lock", True)
        children.remove("worker.lock")
    require(children == expected, "worker attempt gap or replay")
    for name in expected:
        directory(parent / name, True)


def output(out, attempt, spec, review):
    if attempt == "001":
        require(spec["config"]["steps"] == 120 and not os.path.lexists(out), "dirty first run")
        return
    directory(out, True)
    cursor = read(out / "latest.json", private=True)
    require(
        digest(cursor) == review["cursors"][spec["id"]]
        and type(cursor["step"]) is int
        and cursor["file"] == f"step-{cursor['step']:06d}.pt"
        and regular(out / "status").read_text().strip() in ("paused at checkpoint", "complete"),
        "stale restart",
    )
    path = regular(out / cursor["file"], True)
    receipt = read(path.with_suffix(".json"), private=True)
    require(
        receipt["step"] == cursor["step"] and receipt["sha256"] == cursor["sha256"],
        "different restart receipt",
    )


def mounted(work, root, pilot, pin, code):
    require(root == shared(pilot), "wrong worker root")
    m, spec, review, _ = materials(work, root, pilot, pin, mounted=True)
    require(code == root / "release" / m["commit"], "wrong worker code")
    for path in (
        work.parent,
        root / "ledger",
        root / "locks",
        root / "locks" / VERSION,
        root / "results",
        root / "release",
        code,
    ):
        directory(path, True)
    ledger(work.parent, {f"{i:03d}" for i in range(1, int(work.name) + 1)})
    inventory(code, m["release"])
    teacher((root / TEACHER).parent, review["teacher"], mounted=True)
    output(root / "results" / spec["id"], work.name, spec, review)
    active(root, pilot)


if __name__ == "__main__":
    work, root, pilot, pin = sys.argv[1:]
    mounted(Path(work), Path(root), Path(pilot), pin, Path.cwd())
