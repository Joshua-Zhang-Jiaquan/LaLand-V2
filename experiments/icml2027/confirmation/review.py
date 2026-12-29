"""Integration review for the extended preregistration. No dispatcher or test-set loader."""

from data import check
from evaluation import decision, serving
from evaluation.long_context import digest, is_hash
from . import contract, secondary, selection


def evidence_id(lock_id, comparisons, histories, timings):
    """Inventory signed off externally after measurement, separate from the pre-case plan."""
    return digest(
        dict(
            lock=lock_id,
            comparisons={basis: digest(values) for basis, values in comparisons.items()},
            histories=digest(histories),
            timings=digest(timings),
        )
    )


def grid_id(cells):
    """Workload and measurement settings, independent of both models' timings."""
    return digest(
        sorted((r["span"], r["batch"], r["workload"], r["warmups"], r["repeats"]) for r in cells)
    )


def _serving(lock, comparisons, timings):
    basis = lock["serving"]["basis"]
    eff = lock["serving"]["efficient"]
    check(
        basis in decision.BASES and is_hash(eff) and eff != lock["candidate"],
        "efficient control pin",
    )
    rows = {}
    if timings is None:
        return dict(pending=True, grid=rows)
    check(set(timings) == set(lock["runs"]), "missing serving seed")
    for pair in comparisons[basis]:
        seed = str(pair["seed"])
        a = pair["candidate"]["training"]
        t = timings[seed]
        check(
            grid_id(t["candidate"]) == grid_id(t["control"]) == lock["serving"]["grids"][seed],
            "changed serving workload or timing settings",
        )
        if eff == lock["control"]:
            b = pair["control"]["training"]
        else:
            b = t["efficient_training"]
            check(
                b["variant"] == eff
                and decision.training_match(a, b, basis, lock["bands"], lock["hour_tolerance"])[
                    "matched"
                ],
                "unmatched independent efficient control",
            )
        rows[seed] = serving.compare(
            t["candidate"],
            t["control"],
            candidate_sha256=a["checkpoint"],
            control_sha256=b["checkpoint"],
        )
    return dict(
        pending=False,
        grid=rows,
        within_budget=all(r["within_serving_budget"] for r in rows.values()),
        prefill_target=all(
            x["at_target"] for r in rows.values() for x in r["prefill_exponents"].values()
        ),
    )


def review(
    comparisons,
    *,
    lock,
    registered,
    expected,
    inventory,
    histories,
    expected_evidence,
    timings=None,
    previous=None,
    nominees=None,
):
    """Validate identities, report paired outcomes and identify separate unresolved conditions.

    All inputs are private, already authorized records. The caller supplies three independent
    commitments for the preregistration, the sealed panel and the completed result packet.
    """
    contract.verify_lock(lock, registered=registered, expected=expected)
    if lock["stage"] == "transfer":
        check(
            nominees is None
            and type(previous) is dict
            and previous["selection"] == lock["selection"]
            and previous["transfer"] == {k: lock[k] for k in contract.ROLES}
            and lock["previous"] == digest(previous)
            and previous["stage"] == "confirmation"
            and is_hash(previous["protocol"])
            and previous["approved_for_transfer"] is True
            and is_hash(previous["review_sha256"]),
            "missing independent confirmation decision",
        )
    else:
        check(previous is None and type(nominees) is dict, "selection receipt required")
        chosen = selection.score(nominees, expected_sha256=lock["shortlist"])
        check(
            digest(chosen) == lock["selection"]
            and chosen["selected"] == {k: lock[k] for k in contract.ROLES}
            and nominees["shortlist"]["inventory"] == lock["inventory"],
            "wrong nominated pair",
        )
    check(
        expected_evidence == evidence_id(expected, comparisons, histories, timings),
        "changed measured evidence",
    )
    manifest = contract.verify_panels(comparisons, lock, inventory=inventory)
    qualification = contract.histories(comparisons, lock, histories)
    report = decision.review(comparisons, lock=lock, expected_sha256=expected, manifest=manifest)
    additional = secondary.assess(comparisons, lock)
    report.update(
        extension=contract.VERSION,
        registered=registered,
        evidence_id=expected_evidence,
        qualification=qualification,
        secondary=additional,
        secondary_holm={name: entry["p_holm"] for name, entry in additional.items()},
        secondary_pending=False,
        serving=_serving(lock, comparisons, timings),
    )
    for basis in decision.BASES:
        part = report["comparisons"][basis]
        detail = secondary.per_length(comparisons[basis])
        part["lengths"] = detail
        for d, series in detail.items():
            check(series[-1]["far"] == part["languages"][d]["far"], "inconsistent far intervals")
    report["comparisons"]["gpu_hours"]["evidence"]["predeclared_target"] = all(
        r["cost"]["within_target"] for r in qualification
    )
    report["observations"] = dict(
        primary_passed={k: all(v["evidence"].values()) for k, v in report["comparisons"].items()},
        all_boundaries_passed=all(
            r[role]["passed"] for r in qualification for role in contract.ROLES
        ),
        within_cost_target=all(r["cost"]["within_target"] for r in qualification),
        matched_524k_exposure=all(r["cost"]["both_exposed_524k"] for r in qualification),
        serving_pending=report["serving"]["pending"],
    )
    return report
