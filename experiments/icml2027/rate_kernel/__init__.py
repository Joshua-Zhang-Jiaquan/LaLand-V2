"""Verify that the mixed code qualified before running the earlier-key CPU clock."""
from hashlib import sha256
import json
from pathlib import Path

from rate_archive import report

HERE = Path(__file__).resolve().parent
PIN = "a808311e877247f07bddf1daf81b05b328109ac3b4bdf8a0f20627e333666790"


def eligible():
    path = HERE.parent / "rate_archive" / "result.json"
    raw = path.read_bytes()
    if path.is_symlink() or sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized parent")
    data = json.loads(raw)
    comparison = report.validate(data["comparison"])
    if len(comparison["checks"]) != 5 or not all(comparison["checks"].values()):
        raise ValueError("earlier quality gate failed")
    return data
