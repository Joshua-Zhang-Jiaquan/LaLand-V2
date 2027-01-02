"""Constructed interruption, frozen F2 forecasts and ordinary development only."""

from hashlib import sha256
from pathlib import Path

from short_report_262 import require
from vote_state import PIN, parent, stamp, wire
from .schedule import plan

HERE = Path(__file__).resolve().parent
DESIGN = "424d6400ae9d2f2ecd6f788ab391608fb49369548cb451196862752a15dbfb71"


def header():
    old = parent("calibrated_cache")
    require(old["split"] == "development" and old["arm"] == "F2" and old["step"] == 11778
            and old["documents"] == 240 and old["targets"] == 61440 and old["pairs"] == 120
            and stamp(HERE / "DESIGN.md") == DESIGN, "unexpected design or parent")
    names = ("__init__", "index", "mix", "observe", "product", "report", "run", "schedule", "verify")
    files = [HERE / (a+".py") for a in names]
    files += [HERE.parent / p for p in (
        "calibrated_cache/__init__.py", "calibrated_cache/run.py", "calibrated_cache/measure.py",
        "ordinary_backoff/run.py", "ordinary_backoff/score.py", "backoff_state/__init__.py",
        "copy_path/__init__.py", "passage_read/report.py", "region_trust/report.py",
        "vote_state/stats.py", "vote_state/__init__.py", "short_report_262/__init__.py")]
    metadata = {k: old[k] for k in
                ("arm", "checkpoint", "split", "step", "documents", "pairs", "targets", "terms")}
    return dict(metadata, version="interrupted-v1", numpy="1.26.4", design=DESIGN,
                parent=PIN["calibrated_cache"], seed=42, draws=10000, assignment=plan()[2],
                implementation=sha256(wire([stamp(p) for p in files])).hexdigest(),
                pages=23, opening=12288, neural=4096, total=286720,
                interruption=270336, min_lag=274177)
