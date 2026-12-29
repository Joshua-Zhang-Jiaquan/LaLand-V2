"""Read only independently committed aggregate outputs of confirmation.review.review."""

from bisect import bisect_left, bisect_right
import math

from confirmation import contract, stages
from data import check
from evaluation import decision
from evaluation.long_context import digest, is_hash
from .cost import POSITIONS

FLAGS = {
    "matched",
    "causal_gain",
    "net_exact_gain",
    "causal_bound",
    "net_bound",
    "short_language",
    "region_recall",
    "net_recovery",
    "far_recovery",
    "positive_language_seeds",
    "positive_memory_seeds",
    "jointly_positive_seeds",
}


def _boundaries(history, model):
    check(
        history["protocol"] == stages.PROTOCOL
        and history["complete"] is True
        and history["region_metric"] == model["region_metric"]
        and history["passed"] is True
        and history["stopped"] is False,
        "incomplete 200M history",
    )
    for cap, end, row in zip(stages.CAPS, stages.EXPECTED_ENDS, history["checked"], strict=True):
        profile = row["profile"]
        gate = row["boundary"]
        probe = row["check_131072"]
        check(
            row["passed"] is True
            and row["step"] == end
            and row["width"] == cap
            and row["positions"] == decision.exposure(end)["positions"]
            and profile["measured"] == 100
            and profile["safe_headroom"] is True
            and 0 < profile["peak_board_fraction"] < 0.968
            and profile["throughput"] > 0
            and gate["span"] == cap
            and gate["passed"] is True
            and (
                probe["span"] == 131072 and probe["passed"] is True
                if cap in (65536, 262144)
                else probe is None
            ),
            "missing qualified boundary or preflight",
        )


def _matched(match, basis, seed, lock):
    check(
        match["basis"] == basis
        and match["seed"] == seed
        and match["matched"] is True
        and all(
            match["checks"].get(k) is True
            for k in (
                "parameters",
                "same_stage",
                "exposure_stratum",
                "full_positions" if basis == "positions" else "matched_hours",
            )
        )
        and match["candidate"]["band"] == match["control"]["band"],
        "missing paired exposure check",
    )
    for role in contract.ROLES:
        point = match[role]
        step = bisect_left(POSITIONS, point["positions"]) + 1
        actual = decision.exposure(step)
        bands = lock["bands"]
        actual["band"] = min(len(bands) - 2, bisect_right(bands, actual["stage_fraction"]) - 1)
        check(actual == point, "invalid within-stage exposure")
        check(
            point["stage"] == 4
            and point["positions"] == match["positions"][role]
            and match["parameters"][role] == lock["models"][role]["parameters"]
            and (
                point["positions"] == 10**10
                if basis == "positions"
                else lock["trainer_hours"]
                <= match["hours"][role]
                <= lock["trainer_hours"] * (1 + lock["hour_tolerance"]) + 1e-12
            ),
            "incorrect 524K cost, parameter count or exposure",
        )


def _primary(result, lock):
    """Recheck matched-cost numerical conditions independently of the reported booleans."""
    a, b = (result[k] for k in ("causal_relative_gain", "net_exact_gain"))
    for measure, minimum in ((a, 0.005), (b, 0.05)):
        gains = measure["by_seed"]
        check(
            len(gains) == 3
            and all(type(x) in (int, float) for x in gains)
            and measure["positive_seeds"] == sum(x > 0 for x in gains)
            and measure["draws"] == 10000
            and measure["estimate"] >= minimum - 1e-12
            and 0 < measure["ci95"][0] <= measure["ci95"][1],
            "unverified primary gains",
        )
    short, languages = result["short_regression"], result["languages"]
    masked = all(lock["models"][r]["decoder"] == "diffusion" for r in contract.ROLES)
    check(
        sum(x > 0 and y > 0 for x, y in zip(a["by_seed"], b["by_seed"], strict=True)) >= 2
        and set(short) == ({"nll", "masked"} if masked else {"nll"})
        and all(
            set(rows) == set(decision.DOMAINS)
            and all(d["estimate"] <= 0.02 + 1e-12 for d in rows.values())
            for rows in short.values()
        )
        and set(languages) == set(decision.LANGUAGES),
        "unverified joint seeds or language regression",
    )
    for lang in languages.values():
        far = lang["far"]
        check(
            0.70 <= lang["region"] <= 1
            and 0.20 <= lang["net_exact"] <= 1
            and far["documents"] == 100
            and far["draws"] == 10000
            and 0 < far["candidate"]["ci95"][0] <= far["candidate"]["ci95"][1],
            "unverified region or independent distant recovery",
        )


def _grid(serving):
    check(
        serving["pending"] is False
        and serving["within_budget"] is True
        and set(serving["grid"]) == {"42", "43", "44"},
        "confirmation serving evidence required",
    )
    for grid in serving["grid"].values():
        cells = grid["cells"]
        check(
            grid["within_serving_budget"] is True
            and len(cells) == 10
            and {(c["batch"], c["span"]) for c in cells}
            == {(batch, cap) for batch in (1, 8) for cap in stages.CAPS}
            and all(
                c["within_serving_budget"] is True and 0 < c["elapsed_ratio"] <= 1.3 + 1e-12
                for c in cells
            ),
            "incomplete or over-budget serving grid",
        )


def verify(reg, review, handoff):
    """Check public linkage and the existing aggregate gates. Private replay remains external."""
    old = reg.packet["intent"]
    check(
        digest(review) == handoff["review_sha256"]
        and review["registered"] == reg.registered
        and review["protocol"] == handoff["protocol"]
        and is_hash(handoff["protocol"])
        and review["extension"] == contract.VERSION
        and review["stage"] == "confirmation"
        and review["seeds"] == [42, 43, 44]
        and review["primary"] == "gpu_hours"
        and is_hash(review["evidence_id"])
        and review["review_required"] is True
        and review["secondary_pending"] is False
        and set(review["secondary_holm"]) == set(old["secondary"])
        and set(review["comparisons"]) == set(decision.BASES),
        "incomplete or unrelated review",
    )
    observations = review["observations"]
    check(
        observations["all_boundaries_passed"] is True
        and observations["within_cost_target"] is True
        and observations["matched_524k_exposure"] is True
        and observations["serving_pending"] is False,
        "missing confirmation gates",
    )
    for basis in decision.BASES:
        result = review["comparisons"][basis]
        flags = result["evidence"]
        check(
            set(flags) == (FLAGS | {"predeclared_target"} if basis == "gpu_hours" else FLAGS)
            and all(type(v) is bool for v in flags.values())
            and flags["matched"]
            and observations["primary_passed"][basis] is all(flags.values())
            and (basis != "gpu_hours" or all(flags.values()))
            and len(result["training"]) == 3,
            "missing paired or matched-cost primary evidence",
        )
        if basis == "gpu_hours":
            _primary(result, old)
        for seed, match in zip(review["seeds"], result["training"], strict=True):
            _matched(match, basis, seed, old)
    for i, (seed, row) in enumerate(zip((42, 43, 44), review["qualification"], strict=True)):
        for role in contract.ROLES:
            _boundaries(row[role], old["models"][role])
            final = review["comparisons"]["positions"]["training"][i]
            early = review["comparisons"]["gpu_hours"]["training"][i]
            check(
                final["hours"][role] >= early["hours"][role]
                and (final["hours"][role] == early["hours"][role])
                == (final[role]["positions"] == early[role]["positions"]),
                "impossible matched-cost chronology",
            )
        cost = row["cost"]
        times = review["comparisons"]["gpu_hours"]["training"][i]["hours"]
        a, b = (times[role] for role in contract.ROLES)
        check(
            row["seed"] == seed
            and cost["within_target"] is True
            and cost["both_exposed_524k"] is True
            and cost["target"] == old["trainer_hours"]
            and 0 <= cost["max_relative_overshoot"] <= old["hour_tolerance"]
            and math.isclose(
                max(a, b) / cost["target"] - 1, cost["max_relative_overshoot"], abs_tol=1e-12
            )
            and math.isclose(
                max(a, b) / min(a, b) - 1, cost["relative_difference"], abs_tol=1e-12
            ),
            "inconsistent 200M matched trainer cost",
        )
    _grid(review["serving"])
