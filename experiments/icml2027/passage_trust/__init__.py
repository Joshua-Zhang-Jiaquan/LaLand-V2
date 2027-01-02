"""Bind the new calculations to the published paired panels."""

from hashlib import sha256
import json
from pathlib import Path

from passage_read import header as earlier_header
from short_report_262 import require
from vote_state import SCOPES, stamp, wire

HERE = Path(__file__).resolve().parent
PLAN = "a067d3df3b45de108071363a1f6b949a01a00240181ee535b97a3bedf3d2ea2b"
PIN = {
    "ordinary": "af2a4064b435243f88d0c08d49a13ca563ee469c5d093d3593e15ec4af3d2fe3",
    "packed": "c117713a96db336e942e5177a52b621cfb4836f1afe76ca3feadd65ee378b96e",
}


def previous(panel, result=None):
    require(type(panel) is str and panel in SCOPES, "unknown panel")
    data = (HERE.parent / "passage_read" / (panel + ".json")).read_bytes()
    require(sha256(data).hexdigest() == PIN[panel], "unexpected earlier panel")
    old = json.loads(data)
    require(wire(old) == data and wire(old["source"]) == wire(earlier_header(panel)),
            "earlier implementation changed")
    if result is not None:
        require(wire(result) == data, "earlier evidence changed")
    return old


def header(panel):
    source = previous(panel)["source"]
    require(stamp(HERE / "DESIGN.md") == PLAN, "changed study")
    units = ("__init__", "mix", "index", "evidence", "observe", "report", "verify", "run")
    pin = sha256(wire([stamp(HERE / (name + ".py")) for name in units])).hexdigest()
    return dict(source, version="passage-trust-v1", parent=PIN[panel],
                design=PLAN, implementation=pin)
