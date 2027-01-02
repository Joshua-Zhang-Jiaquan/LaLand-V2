"""Two scheduled sources at the registered pre-exposure checkpoint."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = "8fd64ff3d5ee8f2bb31e89008a159c6d44dac202880ccafe7d8bba1d0759a918"
DESIGN = "f0bfbcc178ceec6fb7d3215a4860883503714f9be7abf38baa38464e2b38273f"
TERMS = "e87759dd5ae139e893cd1d43446ebd9ce3f21280c2b0e1a734c688acbdc636ba"
CUT, EDGE, FULL, TARGETS = 3840, 4096, 266240, 256
PREFIX = FULL - TARGETS


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def fingerprint(path):
    require(path.is_file() and not path.is_symlink(), "expected a file")
    return sha256(path.read_bytes()).hexdigest()


def anchors():
    result = HERE.parent / "source_262" / "evidence" / "step-11650.json"
    require(
        fingerprint(result) == PANEL
        and fingerprint(HERE / "DESIGN.md") == DESIGN
        and fingerprint(HERE.parent / "opening_direction/__init__.py") == TERMS,
        "changed design, earlier evidence or numerical kernel",
    )
    source = json.loads(result.read_bytes())
    row = source["eligibility"][1]
    require(
        source["split"] == "training"
        and source["eligible_for_selection"] is False
        and row["arm"] == "F2"
        and row["positions"] == 8926258176,
        "wrong training checkpoint",
    )
    return row


def expected(audit):
    require(type(audit) is bool, "wrong window flag")
    count = 6 if audit else 3
    return dict(
        committed=count * PREFIX,
        reconstructed=count * PREFIX,
        decodes=count * 2 + 3 * audit,
        tiles=12,
        vocab_rows=768,
        **({"mutations": 3} if audit else {}),
    )
