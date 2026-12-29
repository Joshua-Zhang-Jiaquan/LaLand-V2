"""Link existing public reviewer aggregates to one independently attested 200M result."""

import math

from claim_audit import cost, distance, protocol as audit
from confirmation import contract
from data import check
from evaluation import decision
from long_training import contract as c


def attestation(prior, review, handoff, aggregate):
    """A commitment to the association, which must be independently authenticated."""
    return dict(
        approved_roster=prior.approved,
        registered=prior.registered,
        evidence=review["evidence_id"],
        protocol=review["protocol"],
        review_sha256=c.digest(review),
        decision_sha256=c.digest(handoff),
        audit_sha256=c.digest(aggregate),
        audit_program=audit.analysis_id(),
    )


def _far(result, review, basis):
    check(set(result) == set(decision.LANGUAGES), "missing far language")
    for lang, item in result.items():
        effect = item["net_exact"]
        expected = review["comparisons"][basis]["languages"][lang]["far"]
        check(
            effect == expected
            and effect["draws"] == 10000
            and effect["documents"] == 100
            and 262144 < item["min_gap"] <= item["max_gap"] < 524288
            and set(item["rates"]) == set(contract.ROLES),
            "unrelated far-evidence cohort",
        )
        for k, v in item["rates"].items():
            check(
                all(type(v[x]) in (int, float) and 0 <= v[x] <= 1 for x in distance.FIELDS)
                and math.isclose(v["exact"] - v["removed"], effect[k]["estimate"], abs_tol=1e-12),
                "changed independent recovery measurement",
            )


def _serving(pair, reference):
    check(
        reference["complete_meter"] is True
        and pair["prefill_exponents"] == reference["prefill_exponents"]
        and pair["power_complete"] == reference["power_available"],
        "different serving comparison",
    )
    for original, cell in zip(reference["cells"], pair["cells"], strict=True):
        check(
            set(cell) == set(original) | {"candidate", "efficient"}
            and all(cell[k] == v for k, v in original.items()),
            "unrelated timing cell",
        )
        rates = []
        for arm in ("candidate", "efficient"):
            row = cell[arm]
            rate = row["gpu_seconds_per_token"]
            check(
                audit.positive(rate)
                and audit.integer(row["repeats"], 1)
                and audit.integer(row["warmups"], 1)
                and all(audit.positive(row[k]["p50"]) for k in cost.CLOCKS)
                and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"],
                "missing measured serving costs",
            )
            cost._meter(row["meter"], cell["batch"] * cell["span"], arm == "candidate")
            rates.append(rate)
        check(
            math.isclose(rates[0] / rates[1], cell["elapsed_ratio"], rel_tol=1e-10),
            "serving costs do not reproduce the reported ratio",
        )


def validate(prior, review, handoff, aggregate, *, expected):
    """The underlying sealed-panel replay and reviewer provenance stay with their owners."""
    binding = attestation(prior, review, handoff, aggregate)
    check(
        c.is_hash(expected)
        and c.digest(binding) == expected
        and binding["review_sha256"] == handoff["review_sha256"]
        and set(aggregate)
        == {
            "version",
            "stage",
            "fixture",
            "review_required",
            "pairs",
            "interval",
            "matching",
            "serving_basis",
            "serving",
            "constructed_far",
        }
        and set(review)
        == {
            "stage",
            "protocol",
            "seeds",
            "bootstrap_seed",
            "interval",
            "primary",
            "comparisons",
            "secondary_holm",
            "secondary_pending",
            "review_required",
            "extension",
            "registered",
            "evidence_id",
            "qualification",
            "secondary",
            "serving",
            "observations",
        }
        and aggregate["version"] == audit.VERSION
        and aggregate["stage"] == "confirmation"
        and aggregate["fixture"] is False
        and aggregate["review_required"] is True
        and aggregate["pairs"] == 3
        and aggregate["interval"] == review["interval"] == "seed and stratified documents"
        and review["bootstrap_seed"] == decision.SEED
        and aggregate["serving_basis"] == prior.packet["intent"]["serving"]["basis"]
        and set(aggregate["constructed_far"]) == set(decision.BASES),
        "unverified confirmation and measurement association",
    )
    check(
        all(v is True for v in aggregate["matching"].values())
        and aggregate["matching"]
        == {
            "positions": True,
            "gpu_hours": True,
            "all_boundaries_passed": True,
            "within_cost_target": True,
            "matched_524k_exposure": True,
        }
        and aggregate["serving"]["within_budget"] is True
        and aggregate["serving"]["prefill_target"] == review["serving"]["prefill_target"],
        "prior confirmation did not meet exposure and serving gates",
    )
    for basis in decision.BASES:
        _far(aggregate["constructed_far"][basis], review, basis)
    for row, seed in zip(aggregate["serving"]["pairs"], ("42", "43", "44"), strict=True):
        _serving(row, review["serving"]["grid"][seed])
    return binding
