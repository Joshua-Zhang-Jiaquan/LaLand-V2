"""Fixed populations, source pins and causal development criteria."""
import json
from hashlib import sha256
from pathlib import Path

from short_report_262 import require
from vote_state import SCOPES, TOL, header as parent_header, stamp, wire

HERE = Path(__file__).resolve().parent
PLAN = "fd430a2c51442e8c43aa71e1a3a24badbdf072df61711faec101a9b2a4e664bb"
PUB = {"ordinary": "7a206aaa626f2cdd9c4cb1029419e19ef1efb86a788faf7c7c6a508223c29633",
       "packed": "3c6b1b9d030cc0e1c3e0161619d75f12c7a41a9cdad5934b0a3189fbcbea4e60"}
MODES = ("pool", "region", "stripe")
VIEWS = ("intact", "exchange")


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
    files = ["__init__", "state", "reference", "observe", "run", "report", "verify"]
    pins = [stamp(HERE / (name + ".py")) for name in files]
    n = previous(panel)
    return dict(version="region-trust-v1", panel=panel, model="F2", step=11778,
                pairs=n["pairs"], domains=n["domains"], seed=42, draws=10000,
                targets=n["targets"], width=n["width"], opening=n["opening"],
                minimum_lag=n["minimum_lag"], numpy=n["numpy"], design=PLAN,
                groups=n["opening"] // 4096, parent=PUB[panel],
                implementation=sha256(wire(pins)).hexdigest())
