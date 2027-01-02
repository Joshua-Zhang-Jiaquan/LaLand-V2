"""Paired retrieval controls on identical frozen target probabilities."""

from hashlib import sha256
from pathlib import Path
import json

from short_report_262 import require
from vote_state import wire


BASES = ("C4_16", "RL", "RA")
MIXES = ("select", "rotate", "pool", "bag", "stop")
PATHS = ("base", *MIXES)
EDIT = (0, 15, 16, 31, 32, 123, 255)
ROOT = Path(__file__).resolve().parent
PLAN = "c38e5105a47c35088a70ee8d3bcd2d34dce5569a4c9d573e6f1ce0be2e4c51e6"
PREVIOUS = "253cc5ab67d198fbe9eac939efe1e3d402305d98bcd429822355623fe0930674"


def parent():
    raw = (ROOT.parent / "crossed_history/result.json").read_bytes()
    require(sha256(raw).hexdigest() == PREVIOUS, "incorrect crossed histories")
    return json.loads(raw)


def header():
    earlier = parent()
    require(sha256((ROOT / "DESIGN.md").read_bytes()).hexdigest() == PLAN,
            "changed protocol")
    units = [ROOT / (k + ".py") for k in ("__init__", "score", "report", "verify", "run")]
    units.extend(ROOT.parent / p for p in (
        "passage_trust/index.py", "passage_trust/evidence.py", "passage_read/index.py",
        "passage_read/reference.py", "history_profile/__init__.py", "width_trial/__init__.py",
    ))
    pins = [sha256(p.read_bytes()).hexdigest() for p in units]
    return dict(version="passage-overlap-v1", design=PLAN, parent=PREVIOUS,
                implementation=sha256(wire(pins)).hexdigest(), setting="mid",
                bases=list(BASES), neural=4096, history=16384, suffix=256,
                **{k: earlier[k] for k in ("inputs", "linked_targets", "mode", "model",
                                          "panel_digest", "positions", "seed", "source", "step")})
