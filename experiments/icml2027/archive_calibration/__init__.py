"""Calibration of sparse lookup votes on the archived constructed endpoint."""

from pathlib import Path

from backoff_state.table import verify as parent
from short_report_262 import require
from short_report_262.evidence import digest, file_hash, read

HERE = Path(__file__).resolve().parent
PLAN = "131049bcf113d8b4e5cd2aef98b21a8513e1a4d61ea7fd2fe12d020023feaaf3"
PRIOR = "95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b"
ENDPOINT = "6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0"
RULE = "01a4e5bdc61f1839a7a2b0bd4415735c5c7ecbfbae88e705ea043ba728adeaf6"
ORACLE = "74abc952168e24551395839fdbb1bbfa1fb6df0b20405b3bcfa54c8fea5a75ba"
VIEWS = ("intact", "recent", "exchange")
LEVELS = ("native", "adaptive", *VIEWS)
REFERENCES = ("adaptive", "recent", "exchange")
AUDITS = ("error", "exact_regret", "short_regret", "pair_regret", "native_excess")
COUNTS = ("exact", "short", "exact_votes", "ties_kept", "short_votes",
          "exact_supported", "short_supported", "opening_votes", "crossing_votes")
TOL = 2e-10


def parents():
    # The prior verifier follows the chained commitments through the endpoint.
    old = parent(HERE.parent / "backoff_state/result.json", PRIOR)
    stage = read(HERE.parent / "short_endpoint/trained-11778.json", ENDPOINT)
    native = stage["results"]["outcomes"]["all"]["paths"]["short.native"]
    return old, native


def header(old):
    frozen = HERE.parent / "calibrated_cache"
    require(file_hash(HERE/"DESIGN.md") == PLAN and file_hash(frozen/"__init__.py") == RULE
            and file_hash(frozen/"reference.py") == ORACLE, "changed rule or protocol")
    files = ("__init__", "measure", "run", "stats", "table")
    code = digest([file_hash(HERE/(m+".py")) for m in files] + [old["implementation"]])
    fields = ("arm", "step", "positions", "split", "population", "seed", "select", "numpy",
              "width", "opening", "pairs", "targets")
    return dict(version="archive-calibration-v1", parent=PRIOR, endpoint=ENDPOINT,
                implementation=code, rule=RULE, oracle=ORACLE, design=PLAN, draws=10000,
                minimum_lag=265969, **{k: old[k] for k in fields})


def decisions(effects):
    def sign(e):
        a, b = e["band95"]
        if e["scale"] == 0:
            return "unresolved"
        return "gain" if a > 0 else "loss" if b < 0 else "unresolved"
    signs = {k: sign(effects[k]) for k in REFERENCES}
    return dict(**signs, extra_history=signs["recent"] == signs["exchange"] == "gain")
