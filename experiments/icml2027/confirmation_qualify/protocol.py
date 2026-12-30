"""The one-shot resource envelope, software identity and synthetic shapes."""

from hashlib import sha256
from pathlib import Path
import sys

from data import check, sha
from confirmation_training import registration as reg
from long_training import contract as c

VERSION = "confirmation-h100-smoke-v2"
RUNTIME = "e8eecec02fe951e0bd278d72d2b1f88bd12eb9580e2dd58b051e0d07287a622d"
WORLD = 8
CALLS = (1, 2, 2, 2, 3, 4, 5, 6)
PROFILE = (3, 4, 5, 6)
WIDTH = 16384
POSITIONS = WIDTH * 4 * WORLD
# These are row placement and stochastic address probes only.
CASES = tuple(
    (seed, step) for seed in (42, 43, 44) for step in (128, 8834, 10882, 11394, 11650, 11778)
)
MAX_SECONDS = 1800
DEADLINE = 1500
MAX_RECEIPT = 2**21
LIMIT = 0.968
GROUPS = 32
BLOCK_DIM = 160
ABS_NOISE = 3e-5
GRAD_ABS = 3e-6
GRAD_REL = 2e-4
REPLAY_ABS = 1e-5
REPLAY_REL = 0.002
FILES = ("__init__", "__main__", "fixtures", "oracle", "protocol", "verify", "worker")


def source(release_sha256, *, worker=False):
    check(c.is_hash(release_sha256) and reg.sources() == RUNTIME, "unapproved execution runtime")
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    check(here == root / "experiments/icml2027/confirmation_qualify", "unexpected module location")
    check(sorted(p.stem for p in here.glob("*.py")) == sorted(FILES), "wrong smoke source")
    for name, module in tuple(sys.modules.items()):
        if (
            name.split(".")[0] == "confirmation_qualify"
            and "tests" not in name.split(".")
            and getattr(module, "__file__", None)
        ):
            check(Path(module.__file__).resolve().parent == here, "mixed qualification modules")
    files = {}
    for name in FILES:
        path = here / (name + ".py")
        check(path.resolve() == path and path.is_file(), "redirected worker code")
        files[str(path.relative_to(root))] = sha(path)
    from confirmation_ops import matrix_meter

    meter = here.parent / "confirmation_ops" / "matrix_meter.py"
    check(meter.resolve() == meter == Path(matrix_meter.__file__).resolve(), "unexpected meter")
    files[str(meter.relative_to(root))] = sha(meter)
    verify_archive(root, release_sha256, files, worker)
    return dict(
        protocol=VERSION,
        runtime_sha256=RUNTIME,
        source_sha256=c.digest(files),
        release_sha256=release_sha256,
    )


def verify_archive(root, release_sha256, files, worker):
    ledger = root / "files.sha256"
    if worker or ledger.exists():
        check(
            ledger.is_file() and not ledger.is_symlink() and sha(ledger) == release_sha256,
            "wrong release",
        )
        manifest = ledger.read_text()
        reg.manifest(dict(manifest=manifest, release_sha256=release_sha256))
        entries = {
            name: pin for pin, name in (line.split("  ", 1) for line in manifest.splitlines())
        }
        check(all(entries.get(k) == v for k, v in files.items()), "smoke absent from release")


def write_new(path, record):
    raw = c.canonical(record)
    check(len(raw) <= MAX_RECEIPT, "oversized report")
    with path.open("xb") as fp:
        fp.write(raw)
    expected = sha256(raw).hexdigest()
    check(sha(path) == expected, "write verification")
    return expected


def read_pin(path, expected):
    check(
        path.is_file() and path.resolve() == path and 0 < path.stat().st_size <= MAX_RECEIPT,
        "invalid receipt path",
    )
    return c.checked_plan(path, expected)
