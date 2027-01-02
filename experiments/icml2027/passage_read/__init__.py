"""Reconcile the old adaptive forecasts before measuring passage retrieval."""
import json
from hashlib import sha256
from pathlib import Path

from short_report_262 import require
from vote_state import SCOPES, header as parent_header, stamp, wire

HERE = Path(__file__).resolve().parent
PLAN = "92f96a8406c1aac5ae93f41046f770a9eb7046a0692efb7e1293579a4a93922d"
PUB = {"ordinary": "7a206aaa626f2cdd9c4cb1029419e19ef1efb86a788faf7c7c6a508223c29633",
       "packed": "3c6b1b9d030cc0e1c3e0161619d75f12c7a41a9cdad5934b0a3189fbcbea4e60"}


def previous(panel, summary=None):
    """Require the complete earlier result, with the frozen implementation."""
    path = HERE.parent / "vote_state" / (panel + ".json")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PUB[panel], "wrong prior panel")
    record = json.loads(raw)
    require(wire(record) == raw and all(record[k] == v for k, v in parent_header(panel).items()),
            "changed production source")
    if summary is not None:
        require(summary == record and wire(summary) == raw, "previous panel did not reproduce")
    return record


def header(panel):
    require(stamp(HERE / "DESIGN.md") == PLAN, "changed study")
    files = ["__init__", "mix", "index", "reference", "observe", "run", "report", "verify"]
    pins = [stamp(HERE / (name + ".py")) for name in files]
    require(type(panel) is str and panel in SCOPES, "unknown panel")
    pins.append(stamp(HERE.parent / "region_trust/report.py"))
    n = previous(panel)
    return dict(version="passage-read-v1", panel=panel, model="F2", step=11778,
                pairs=n["pairs"], domains=n["domains"], seed=42, draws=10000,
                targets=n["targets"], width=n["width"], opening=n["opening"],
                minimum_lag=n["minimum_lag"], numpy=n["numpy"], design=PLAN,
                blocks=n["opening"] // 256, key_size=128, gap=16, parent=PUB[panel],
                implementation=sha256(wire(pins)).hexdigest())
