"""Conditional transfer on five frozen 4K development streams."""

from pathlib import Path

from backoff_shared import READERS, check_file, decision, fingerprint, require
from backoff_shared.table import verify as verify_previous

HERE = Path(__file__).resolve().parent
DESIGN = "845547a345aa3fd685706884f2bbeacc4276fb90998fa58d4dc1004fba0c7e52"
PARENT = "9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3"
CACHE = "8ed8a1c04e20f7dc78d44474953fc7e76c8ee11ef9d018f5a039ea8b301efd1f"
SOURCE = HERE.parent / "backoff_shared/result.json"
PAIRS = dict(gain="adaptive", native_gain="base", constant_gain="constant")
PARTS = ("native_supported", "native_unsupported", "adaptive_supported", "adaptive_unsupported")
AUDITS = ("max_error", "exact_excess", "short_excess", "pair_excess", "native_excess")


def parent():
    check_file(HERE / "DESIGN.md", DESIGN)
    cache = HERE.parent / "calibrated_cache"
    require(fingerprint(cache / (k+".py") for k in ("__init__", "measure", "reference", "schema"))
            == CACHE, "calibration changed")
    return verify_previous(SOURCE, PARENT)


def header(old):
    code = fingerprint(HERE / (k + ".py") for k in ("__init__", "run", "table"))
    fields = ("panel", "step", "seed", "draws", "split", "width", "documents", "targets",
              "bytes", "units", "method", "reference", "selection")
    w = old["work"]
    return dict(version="shared-calibration-v1", design=DESIGN, parent=PARENT, cache=CACHE,
                implementation=code, primary="adaptive minus calibrated",
                supported=w["four_correct"] + w["covered"],
                **{k: old[k] for k in fields})
