"""Return a distant vote's original probability share to the native reader."""

from pathlib import Path

from remote_value import CUT, START, TOTAL, TOL
from short_report_262 import require
from short_report_262.evidence import digest, file_hash

HERE = Path(__file__).resolve().parent
PLAN = "b2d4d6adf15f33a4950f3566ba442b877787ece1e57fa859bacfdd4f45a22b90"
PARENT = "d7900eaf359cb9852b17acb4992ae0035baeda93d4a74827def2a72a30137704"
GATES = ("short", "exact", "both")
ACTIONS = ("abstain", "rotate")
CONTROLS = tuple(f"{gate}_{action}" for gate in GATES for action in ACTIONS)
LEVELS = ("intact", *CONTROLS)
LENGTHS = ("one", "two", "three", "exact")
CELLS = ("overlap", "remote_only", "local_only", "neither")
CHECKS = ("conservation", "ledger", "likelihood", "probability_identity", "unchanged_weights")


def parent():
    """The authenticated parent must be installed separately, without a substitute."""
    from remote_value.table import verify

    return verify(HERE.parent / "remote_value/result.json", PARENT)


def header(previous):
    require(file_hash(HERE / "DESIGN.md") == PLAN, "changed abstention protocol")
    modules = ("__init__", "shares", "observe", "stats", "run", "table")
    source = [file_hash(HERE / (module + ".py")) for module in modules]
    fields = (
        "arm",
        "step",
        "positions",
        "seed",
        "width",
        "opening",
        "pairs",
        "targets",
        "split",
        "population",
        "select",
        "numpy",
        "draws",
        "rotation",
        "minimum_lag",
    )
    return dict(
        version="remote-abstain-v1",
        design=PLAN,
        parent=PARENT,
        implementation=digest([*source, previous["implementation"]]),
        **{k: previous[k] for k in fields},
    )


def decisions(contrasts):
    def sign(effect):
        low, high = effect["band95"]
        if not effect["scale"]:
            return "unresolved"
        return "gain" if low > 0 else "loss" if high < 0 else "unresolved"

    results = {name: sign(contrasts[name]) for name in CONTROLS}
    return dict(**results, short_utility=all(results[name] == "gain" for name in CONTROLS[:2]))
