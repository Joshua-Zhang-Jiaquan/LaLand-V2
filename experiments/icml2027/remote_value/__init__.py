"""One-step diagnostics on the registered F2 calibrated development replay."""

from pathlib import Path

from short_report_262 import require
from short_report_262.evidence import digest, file_hash

HERE = Path(__file__).resolve().parent
PLAN = "4c8ba2991f683fd3482c92cc5757da5e9bbebb0b351b85f44dda870571cabfa9"
PARENT = "cb3ee225a275df0bdd34c63510c8503d510776598cdd823d7b0637acc35364ff"
START, CUT, TOTAL = 524032, 258048, 10240
TOL = 2e-10
GATES = ("exact", "short")
PERTURBATIONS = (*GATES, "both")
CONTROLS = (*PERTURBATIONS, "recent")
LEVELS = ("intact", *CONTROLS)
CELLS = ("shared", "intact_only", "control_only", "neither")
WORK = (
    "active",
    "votes",
    "selected",
    "remote",
    "changed_remote",
    "selected_remote",
    "changed_selected",
    "eligible",
    "changed",
    "affected",
)
CONFOUNDS = ("distinct", "weight")


def parent():
    """Check the published parent and all its required public commitments."""
    from archive_calibration.table import verify

    return verify(HERE.parent / "archive_calibration/result.json", PARENT)


def header(prior):
    require(file_hash(HERE / "DESIGN.md") == PLAN, "changed value protocol")
    source = [
        file_hash(HERE / (module + ".py"))
        for module in ("__init__", "measure", "run", "stats", "table")
    ]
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
    )
    return dict(
        version="remote-value-v1",
        design=PLAN,
        parent=PARENT,
        implementation=digest([*source, prior["implementation"]]),
        rotation=CUT // 2,
        minimum_lag=START - CUT + 1,
        **{k: prior[k] for k in fields},
    )


def decisions(contrasts):
    def sign(effect):
        low, high = effect["band95"]
        if effect["scale"] == 0:
            return "unresolved"
        return "gain" if low > 0 else "loss" if high < 0 else "unresolved"

    labels = {k: sign(contrasts[k]) for k in CONTROLS}
    return dict(**labels, joint=labels["both"] == labels["recent"] == "gain")
