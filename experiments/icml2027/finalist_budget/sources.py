"""Authenticate the case-free screen roster and extract only its public timing inputs."""

from hashlib import sha256
import math
from pathlib import Path

from shortlist_audit import audit, verify

HERE = Path(__file__).resolve().parents[1]
PUBLIC = HERE.parents[1] / "results/icml2027/qualification"
FILES = {
    "shortlist-38.json": "71cc1f231d98094945d467541d7bb9d3cf5c4c1c8cb4babcbce93eb458c236c0",
    "clocks-dec30-38.json": "7a761c9ad364d156e17ad50a6ce9cae14424d76805cdbbe7371cef451973e889",
    "clock-fit-dec30-38.json": "d8f23b76f5379612f1bc44c0e4d954791510848b557e77a242b49baa5aa07a72",
}
# Schedule, trainer, development, budget and exposure rules used in this projection.
RULES = (
    "../hl-block200/data.py",
    "confirmation/contract.py",
    "confirmation_ops/cohort.py",
    "confirmation_ops/policy.py",
    "confirmation_training/registration.py",
    "confirmation_training/worker.py",
    "confirmation_window/__init__.py",
    "evaluation/controls.py",
    "evaluation/decision.py",
    "evaluation/development.py",
    "long_training/worker.py",
    "ops/controller.py",
    "phase_d_parent/roster.py",
    "staged_training/contract.py",
    "staged_training/worker.py",
)
MANIFEST = "4cbecf0a012f4c6d8e556f1e1d8d2f7e5fc773f21d6abdd083ed40dd6f381f42"
LOOP = ("s30", "s28")
SINGLE = ("s27", "s37")
BATCH = 32 * 16384


def require(condition):
    if not condition:
        raise ValueError("Unexpected roster, protocol or timing inputs")


def extract(summary):
    picks = summary["development_picks"]
    require(
        summary["status"] == "complete_inventory"
        and len(summary["objectives"]["reports"]) == 6
        and summary["reviewed_components"] == summary["qualified"] == 32
        and summary["matched_cost"] is summary["selection_ready"] is False
        and summary["timing"]["status"] == "projected_window"
        and set(picks) == {"loop", "single"}
    )
    out = {}
    for role, keys in (("loop", LOOP), ("single", SINGLE)):
        rows = {name.split("-")[0]: name for name in picks[role]}
        require(set(rows) == set(keys) and len(picks[role]) == 2)
        for key in keys:
            name = rows[key]
            r = summary["components"][name]
            est = r["clock"]["estimates"]
            price = summary["timing"]["projection"]["projections"][name]["estimated_endpoint"]
            # Reconcile the pre-write 2048 anchor. Twelve intervals end in
            # eleven ordinary validations and saves, then one full validation.
            train = (2048 - 512) * est["ordinary"]
            overhead = 11 * (est["evaluation"] + est["save"]) + est["final"]
            require(
                (r["rounds"] > 1) == (role == "loop")
                and r["qualified"] is True
                and r["prep"] == 0
                and all(math.isfinite(x) and x > 0 for x in (*est.values(), r["rate"]))
                and est["final"] >= est["evaluation"]
                and math.isclose(
                    price, r["exit_hours"] + train + overhead, abs_tol=1e-12, rel_tol=0
                )
            )
            out[key] = dict(
                arm=name,
                report_sha256=r["report_sha256"],
                profile_rate=r["rate"],
                exit_512=r["exit_hours"],
                clock_estimates=est,
                ordinary_513_to_2048=train,
                overhead_513_to_2048=overhead,
                projected_2048=price,
                rate_from_2048=2048 * BATCH / (450 * price),
            )
    return out


def load():
    manifest = "".join(f"{sha256((HERE / p).read_bytes()).hexdigest()}  {p}\n" for p in RULES)
    require(sha256(manifest.encode()).hexdigest() == MANIFEST)
    roster, clocks, fit = FILES
    summary = audit(PUBLIC / clocks, FILES[clocks], fit=PUBLIC / fit, fit_sha256=FILES[fit])
    verify(summary, PUBLIC / roster, FILES[roster])
    return extract(summary)
