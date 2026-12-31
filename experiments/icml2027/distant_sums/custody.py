"""Private, externally pinned response receipts. No model loading or case access."""

import hashlib
import json
import os
import re
from pathlib import Path

from data import schedule, sha

from .panel import LANGUAGES, PER_LANGUAGE, SPANS, VERSION, check, fingerprint

LEGACY = "241872d37bad88c213c6c41265ffe912ed6ddb23e6a1eb644b79e5257f529eeb"
ORIGINAL = "c013e5bc8c0284fa835e272689c260f384889f7e5e8e5e5f90248f12f6ceb783"
NAMES = ["bind.json"] + [
    f"{lang}-{i:02d}.json" for lang in LANGUAGES for i in range(PER_LANGUAGE)
]
STEPS = tuple(schedule())


def valid_pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate(identity, expected, span):
    cycle, step = identity["cycle"], identity["step"]
    check(
        set(identity)
        == {
            "arm",
            "cycle",
            "step",
            "checkpoint",
            "seed",
            "source",
            "release",
            "positions",
        }
        and identity["arm"] in ("F1", "F2", "H1", "H2")
        and type(identity["seed"]) is int
        and identity["seed"] == 42
        and type(cycle) is int
        and cycle in (3, 4)
        and type(step) is int
        and 120 <= step <= len(STEPS)
        and (cycle == 4 or step in (120, 512, 2048))
        and all(valid_pin(identity[k]) for k in ("checkpoint", "source", "release"))
        and identity["checkpoint"] == expected
        and type(identity["positions"]) is int
        and identity["positions"] == sum(n * b for _, n, b in STEPS[:step])
        and type(span) is int
        and span in SPANS
        and span <= SPANS[STEPS[step - 1][0]],
        "wrong checkpoint, data cursor or unentered context stage",
    )


def implementation(cycle):
    import torch

    if cycle == 4:
        from cycle_four import campaign
    else:
        from cycle_three import campaign

    return fingerprint(
        dict(
            model=campaign.identity("research"),
            torch=torch.__version__,
            files={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        )
    )


def registration(identity, expected, panel, span, *, legacy=False):
    validate(identity, expected, span)
    out = dict(version=VERSION, panel=panel, span=span, identity=identity)
    if legacy:
        check(
            panel == ORIGINAL
            and span == 16384
            and identity["cycle"] == 4
            and identity["step"] == 128,
            "legacy scope",
        )
    else:
        out.update(
            binding="responses-v2", implementation=implementation(identity["cycle"])
        )
    return out


def emit(path, value):
    """Create once and sync both contents and directory entry."""
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("xb") as f:
        try:
            os.fchmod(f.fileno(), 0o600)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def consume(receipt, path):
    """Hash exactly the bytes we decode, in the same format as GNU sha256sum."""
    check(path.is_file() and not path.is_symlink(), "missing or redirected evidence")
    raw = path.read_bytes()
    receipt.update(f"{hashlib.sha256(raw).hexdigest()}  {path.name}\n".encode())
    return json.loads(raw)


def snapshot(folder, pin, writing):
    """Authenticate the complete prefix before resuming, or all 41 files before replay."""
    check(folder.is_dir() and not folder.is_symlink(), "wrong private directory")
    files = {
        p.name
        for p in folder.glob("*.json")
        if p.name == "bind.json"
        or p.name.startswith(tuple(f"{lang}-" for lang in LANGUAGES))
    }
    check(
        files == set(NAMES[: len(files)]) and 0 < len(files) <= len(NAMES),
        "noncontiguous results",
    )
    check(writing or len(files) == len(NAMES), "incomplete results")
    receipt = hashlib.sha256()
    records = [consume(receipt, folder / name) for name in NAMES[: len(files)]]
    check(
        (writing and len(files) == 1 and pin is None) or pin == receipt.hexdigest(),
        "missing or changed receipt",
    )
    return records, receipt
