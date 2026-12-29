"""Closed source identity, fixed workload and replay counts. No GPU imports."""

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

VERSION = "synthetic-ce-h100-v1"
WORLD = 8
WARMUP, PAIRS = 20, 100
BLOCK, RESAMPLES = 10, 10000
CAP, SOFT = 1800, 1660
BOARD = 0.968
ALLOCATOR_FRACTION = 0.65
MODES = ("native", "anchor", "fused_anchor")
ROWS = (1, 31, 127, 128, 129, 1023, 1024)
TILES = (64, 128, 256)
CHUNK, VOCAB, TARGETS = 1024, 248070, 246997
SCENARIOS = (
    ("s17-fixed", 10, 10),
    ("s21-fixed", 8, 8),
    ("s17-payload", 10, 19),
    ("s21-payload", 8, 15),
)
TIMINGS = tuple((tag, b, c, tile) for tag, b, c in SCENARIOS for tile in TILES)
CASES = (
    tuple((kind, n, 1, 1) for kind in ("scores", "head") for n in ROWS)
    + (
        ("tail", 1055, 1, 1),
        ("tail-retained", 1055, 1, 2),
    )
    + tuple((tag, 0, b, c) for tag, b, c in SCENARIOS)
)
ROOT = Path(__file__).resolve().parents[3]
PREFIX = "experiments/icml2027/"
MODULES = {
    "vocab_qualify": "__init__ __main__ protocol trial runner verify",
    "vocab_probe": "__init__ buffered anchored",
    "architecture": "__init__ archive config copy_read decoder lexical mass_audit memory network refinement routing vocabulary",
}
FILES = tuple(
    sorted(
        [
            "experiments/hl-block200/model.py",
            *(
                PREFIX + package + "/" + module + ".py"
                for package, modules in MODULES.items()
                for module in modules.split()
            ),
        ]
    )
)
TRACE_MAX = 12 << 20


def check(test, why):
    if not test:
        raise ValueError(why)


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def digest(obj):
    return sha(encoded(obj))


def local():
    result = {}
    for rel in FILES:
        path = ROOT / rel
        check(path.is_file() and path.resolve() == path, "dependency absent or redirected")
        result[rel] = sha(path.read_bytes())
    return result


def source(mode, expected, manifest, *, worker=False):
    """Verify the externally pinned release and the exact imported dependency bytes."""
    check(
        pin(expected)
        and mode in MODES
        and type(manifest) is str
        and len(manifest) < 2**20
        and sha(manifest.encode()) == expected,
        "release identity",
    )
    entries = {}
    for line in manifest.splitlines():
        key, name = line.split("  ")
        check(
            pin(key)
            and name not in entries
            and name.startswith("experiments/")
            and ".." not in Path(name).parts,
            "invalid source entry",
        )
        if worker:
            file = ROOT / name
            check(file.is_file() and file.resolve() == file, "missing or redirected release file")
            with file.open("rb") as handle:
                check(
                    hashlib.file_digest(handle, "sha256").hexdigest() == key, "release file changed"
                )
        entries[name] = key
    files = local()
    check(all(entries.get(k) == v for k, v in files.items()), "unapproved qualification source")
    return dict(protocol=VERSION, source_sha256=digest(files), release_sha256=expected, mode=mode)


def check_imports():
    required = {
        "model": "experiments/hl-block200/model.py",
        **{k: PREFIX + k + "/__init__.py" for k in MODULES},
    }
    for package, modules in MODULES.items():
        for unit in modules.split():
            if unit != "__init__":
                required[package + "." + unit] = PREFIX + package + "/" + unit + ".py"
    for name, rel in required.items():
        spec = importlib.util.find_spec(name)
        check(
            spec and spec.origin and Path(spec.origin).resolve() == ROOT / rel,
            "mixed release import",
        )
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in required and getattr(module, "__file__", None):
            check(Path(module.__file__).resolve() in {ROOT / f for f in FILES}, "unapproved import")


def rank_rows(rank):
    check(type(rank) is int and 0 <= rank < WORLD, "rank outside grid")
    return TARGETS // WORLD + int(rank < TARGETS % WORLD)


def seed(rank, n):
    return 762337 + rank * 100000 + n


def calls(n, keep, *, original, chunk=CHUNK):
    """The buffered retained prefix bypasses Model._ce. Replay always enters it twice."""
    parts = (n + chunk - 1) // chunk
    full = min(parts, keep)
    retained = min(n, full * chunk)
    return [
        2 * (parts - full) + (full if original else 0),
        2 * (n - retained) + (retained if original else 0),
    ]


def layouts(case, rank):
    name, rows, b, c = case
    n = rows or rank_rows(rank)
    return dict(case=name, rows=n, seed=seed(rank, n), baseline_keep=b, candidate_keep=c)


def counts(case, rank):
    """Expected forward and backward tensor element inventory for exact comparisons."""
    data = layouts(case, rank)
    n = data["rows"]
    if case[0] == "scores":
        return {"loss": n, "bf16_score_grad": n * VOCAB}
    blocks = (n + 31) // 32
    return dict(
        loss=2 * n + 1,
        hidden=blocks * 32 * 640,
        table=248320 * 256,
        projection=256 * 640,
        values=blocks * 2 * 48 * 64,
        copy=64 * (640 + 128 + 64) + 32 * 32 + 640 + 1 + 32,
    )


def pointer_counts(n, rank):
    hits = missing = absent = 0
    for i in range((n + 31) // 32):
        used = min(32, n - 32 * i)
        if (i + rank) % 3 == 2:
            absent += used
        else:
            hits += min(2, used)
            missing += max(0, used - 2)
    return [hits, missing, absent]
