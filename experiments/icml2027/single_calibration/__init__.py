"""Two externally authenticated development comparisons. Standard library only."""

from hashlib import sha256
from pathlib import Path

from calibrated_cache.table import verify as check_calibration
from ordinary_backoff import check, read, wire
from single_backoff.table import verify as check_adaptive

HERE = Path(__file__).resolve().parent
DESIGN = "750922c468569b108f534215f7633adbd6c6b0121b375f57db8bfbc001e13030"
CAL = "f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947"
CONTROLS = ("calibrated16", "constant16", "redistributed16")
EFFECTS = ("equal_reads", "extra_read", "change")
PARTS = ("all", "vote", "other")
POLICIES = ("adaptive", "calibrated")


def digest(obj):
    return sha256(wire(obj)).hexdigest()


def canonical(path, pin):
    value = read(path, pin)
    check(digest(value) == pin, "noncanonical public evidence")
    return value


def parents(*, backoff, backoff_sha256, calibrated, calibrated_sha256):
    check(calibrated_sha256 == CAL, "unregistered calibration evidence")
    a = check_adaptive(canonical(backoff, backoff_sha256))
    c = check_calibration(canonical(calibrated, CAL))
    check(
        a["receipts"]["L"] == c["terms"] and a["ordinary"] == c["parent"]
        and all(a[k] == c[k] for k in (
            "seed", "step", "positions", "documents", "pairs", "targets", "draws", "split",
        )) and a["selection"] is c["selection"] is False,
        "unmatched development evidence",
    )
    return a, c


def reference(c):
    return dict(
        levels={k: c["levels"][k] for k in CONTROLS},
        view=c["views"]["intact"], diagnostic=c["diagnostic"],
    )


def header(a, c):
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN, "changed design")
    paths = [HERE / (n + ".py") for n in ("__init__", "run", "stats", "table")]
    paths.append(HERE.parent / "calibrated_cache/table.py")
    check(all(p.resolve(strict=True) == p for p in paths), "redirected replay code")
    files = {str(p.relative_to(HERE.parent)): sha256(p.read_bytes()).hexdigest() for p in paths}
    return dict(
        version="single-calibration-v1", design=DESIGN, code=digest(files),
        backoff=digest(a), calibrated=digest(c), intact=digest(reference(c)),
        receipts=a["receipts"], split="development", seed=42, step=11778, positions=10**10,
        documents=240, pairs=120, targets=61440, draws=10000, selection=False, descriptive=True,
    )


def required(p):
    for name in ("backoff", "calibrated"):
        p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
