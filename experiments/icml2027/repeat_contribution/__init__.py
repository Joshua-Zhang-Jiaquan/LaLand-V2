"""Public schema and frozen parent. No numerical or model dependencies."""

from hashlib import sha256
from pathlib import Path

from ordinary_backoff import HERE as PRIOR, check, read, wire
from ordinary_backoff.table import validate

HERE = Path(__file__).resolve().parent
DESIGN = "6d16dc076a9dd6ececd97ad0540a18917557e1d1fe3080c869dddd213d621848"
PARENT = "e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3"
VIEWS = ("local", "intact", "exchange")
HISTORY = ("more_history", "opening")
EFFECTS = {
    "sparse4": ("native4", "adaptive4"),
    "sparse16": ("native4", "intact"),
    "short_keys": ("keyed4", "adaptive4"),
    "more_history": ("adaptive4", "intact"),
    "opening": ("exchange", "intact"),
}
MARGINS = {
    "gate": ("four", "short", "none"),
    "length": ("four_plus", "three", "two", "one", "unsupported"),
    "distance": ("local1_32", "local33_256", "local257_plus", "earlier", "missed", "absent"),
    "support": ("both", "intact_only", "control_only", "neither"),
    "inputs": ("same", "changed"),
}
FIELDS = ("gain", "current", "carried")


def parent():
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN, "changed plan")
    return validate(read(PRIOR / "result.json", PARENT))


def header(old):
    code = {k: sha256((HERE / k).read_bytes()).hexdigest()
            for k in ("__init__.py", "measure.py", "run.py")}
    return dict(version="ordinary-repeat-v1", design=DESIGN, parent=PARENT,
                implementation=sha256(wire(code)).hexdigest(),
                **{k: old[k] for k in ("arm", "step", "seed", "terms", "split",
                                        "documents", "targets", "units", "selection")})


def margins(name):
    return MARGINS if name in HISTORY else {k: MARGINS[k] for k in ("gate", "length", "distance")}
