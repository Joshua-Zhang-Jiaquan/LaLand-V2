"""Single-lookup mixtures on an authenticated, previously scored development panel."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = "6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0"
DESIGN = "584055630c910894815b40689a20bbcc55c40d9908e82144d24d3e25973733be"
NAMES = ("local", "buffer", "full", "equal", "global", "conditional", "final")
VIEWS = ("intact", "truncated", "exchanged")
ADAPT = NAMES[:5]
DISTANCE = VIEWS[1:]
JOINT = DISTANCE + ADAPT
OTHER = ("conditional", "neural_short", "neural_long")
CONTROLS = JOINT + OTHER
GROUPS = dict(distance=DISTANCE, adaptation=ADAPT, joint=JOINT)
LANG = ("english", "chinese")
ATOL = 2e-9


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path, pin):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == pin, "wrong file digest")
    return json.loads(raw)


def parent():
    require(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN,
            "changed comparison")
    return load(HERE.parent / "short_endpoint/trained-11778.json", PREVIOUS)


def decisions(effects):
    return {k: all(effects[name]["bands"][k][0] > 0 for name in group)
            for k, group in GROUPS.items()}
