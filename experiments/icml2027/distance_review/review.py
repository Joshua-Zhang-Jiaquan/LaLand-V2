"""One authorized witness pass, followed by deterministic aggregate-only distance analysis."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from pathlib import Path
import zlib

import numpy as np
from claim_audit import protocol
from claim_audit.review import _decode, review as parent
from data import check
from evaluation import decision
from evaluation.long_context import digest, is_hash
from . import design as d, intervals


VERSION = "controlled-distance-profile-v1"


def profile_id(*, published, registered):
    """Commit the extra descriptive analysis against the original case-free registrations."""
    check(is_hash(published) and is_hash(registered), "missing original commitments")
    files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    return digest(
        dict(
            version=VERSION,
            published=published,
            registered=registered,
            local=files,
            parent=protocol.analysis_id(),
        )
    )


def _clocks(comparisons, lock, matching):
    """Retain paired exposure and cost deviations without releasing checkpoint identities."""
    protocol.keys(
        matching,
        (*d.BUDGETS, "all_boundaries_passed", "within_cost_target", "matched_524k_exposure"),
    )
    check(all(type(v) is bool for v in matching.values()), "invalid cost checks")
    seeds = decision.SEEDS[lock["stage"]]
    traces = set()
    stats = {}
    target = lock["trainer_hours"]
    for basis in d.BUDGETS:
        rows = []
        for s, pair in zip(seeds, comparisons[basis], strict=True):
            a, b = (pair[role]["training"] for role in d.ROLES)
            check(s == pair["seed"] == a["seed"] == b["seed"], "changed training order")
            if basis == "positions":
                traces.update((a["cost_trace"], b["cost_trace"]))
            measurement = decision.training_match(
                a, b, basis, lock["bands"], lock["hour_tolerance"]
            )
            rows.append(
                dict(
                    seed=s,
                    matched=measurement["matched"],
                    steps=[a["step"], b["step"]],
                    hours=[a["hours"], b["hours"]],
                    total_positions=[a["positions"], b["positions"]],
                    positions_at_524288=[measurement[role]["by_stage"][-1] for role in d.ROLES],
                    relative_hours=measurement["hours"]["relative_to_lower"],
                    relative_positions=measurement["positions"]["relative_to_lower"],
                    exposure_bands=[measurement[role]["band"] for role in d.ROLES],
                    relative_parameters=measurement["parameters"]["relative_to_lower"],
                    relative_executed_flops=measurement["executed_flops"]["relative_to_lower"],
                    same_stage_and_band=measurement["checks"]["exposure_stratum"],
                )
            )
        check(all(r["matched"] for r in rows) == matching[basis], "parent pairing changed")
        stats[basis] = rows
    check(len(traces) == 2 * len(seeds), "reused independent training trace")
    hrs = [v for r in stats["gpu_hours"] for v in r["hours"]]
    overshoot = max(hrs) / target - 1
    all_long = all(min(r["positions_at_524288"]) > 0 for r in stats["gpu_hours"])
    check(
        min(hrs) >= target
        and (overshoot <= lock["hour_tolerance"]) == matching["within_cost_target"]
        and all_long == matching["matched_524k_exposure"],
        "inconsistent clock qualification",
    )
    return dict(
        clock=lock["clock"],
        role_order=list(d.ROLES),
        target=target,
        tolerance=lock["hour_tolerance"],
        max_overshoot=overshoot,
        global_clock_spread=max(hrs) / min(hrs) - 1,
        paired_in_seed_order=stats,
    )


def _crosscheck(group, primary, raw, gaps):
    """Reconcile depth estimates with the reader's independently regraded language summary."""
    pooled = primary["net_exact"]
    check(
        pooled["documents"] == 100
        and pooled["strata"] == 5
        and pooled["draws"] == 10000
        and (primary["min_gap"], primary["max_gap"]) == (int(gaps.min()), int(gaps.max())),
        "unmatched pooled panel",
    )
    for label in intervals.METRICS:
        ref = pooled if label == "paired_gain" else pooled[label]
        bins = group["by_original_depth"]
        mean = np.mean([b[label]["estimate"] for b in bins])
        check(abs(mean - ref["estimate"]) < 1e-12, "pooled recovery disagrees")
        if label == "paired_gain":
            seeds = np.mean([b[label]["by_seed"] for b in bins], axis=0)
            check(
                np.allclose(seeds, pooled["by_seed"], rtol=0, atol=1e-12), "unpaired training seeds"
            )
    for j, role in enumerate(d.ROLES):
        rates = primary["rates"][role]
        observed = raw[j].reshape(-1, len(d.ORDER))
        check(
            all(observed[:, k].mean() == rates[name] for k, name in enumerate(d.ORDER)),
            "regraded outcomes changed",
        )


def _analysis(comparisons, lock, verified):
    """The registered review has already authenticated every original outcome bit."""
    seeds = decision.SEEDS[lock["stage"]]
    matching = verified["matching"]
    costs = _clocks(comparisons, lock, matching)
    report = dict(
        version=VERSION,
        fixture=verified["fixture"],
        stage=verified["stage"],
        seeds=list(seeds),
        review_required=True,
        endpoint_changes=False,
        scope="constructed_original_key_only",
        interval=verified["interval"],
        answers_independently_regraded=True,
        routing_independently_regraded=False,
        source_provenance_verified_here=False,
        geometry=d.geometry(),
        distance_ranges={str(k): d.limits(k) for k in d.DEPTHS},
        registered_checks=matching,
        clocks=costs,
        diagnostics=None,
    )
    if not all(matching.values()):
        report["status"] = "distance_comparison_withheld"
        return report
    bits, gaps = d.alignment(comparisons, seeds)
    net = bits[..., d.ORDER.index("exact")] - bits[..., d.ORDER.index("removed")]
    sampling, details = intervals.summarize(net)
    for b, basis in enumerate(d.BUDGETS):
        for l, language in enumerate(d.LANGUAGES):
            parent_row = verified["constructed_far"][basis][language]
            group = details[basis][language]
            rows = bits[b, :, :, l]
            _crosscheck(group, parent_row, rows, gaps[l, ..., 0])
            group["registered_pooled_net"] = parent_row["net_exact"]
            group["by_evidence_location"] = d.interventions(rows, gaps[l])
    report.update(status="additional_diagnostics_only", diagnostics=details, sampling=sampling)
    return report


def _review(intent, reader, profile, pins):
    check(
        is_hash(profile)
        and profile == profile_id(published=pins["published"], registered=pins["registered"]),
        "changed distance registration",
    )
    retained = {}
    calls = []

    @contextmanager
    def watch(name):
        check(name == ("packet", "predictions", "targets")[len(calls)], "unpaired custodian access")
        calls.append(name)
        with reader(name) as raw:
            check(type(raw) is bytes, "immutable recording required")
            if name == "packet":
                retained[name] = zlib.compress(raw, level=1)
            yield raw

    verified = parent(intent, reader=watch, **pins)
    check(
        len(calls) == 3
        and verified["review_required"]
        and verified["stage"] == pins["lock"]["stage"],
        "missing blind review",
    )
    # Keep only the already audited packet bytes in memory. Never reopen any case,
    # target or output. The parent checks every bit against the blind generations.
    comparisons = _decode(zlib.decompress(retained.pop("packet")))["comparisons"]
    result = _analysis(comparisons, pins["lock"], verified)
    digest(result)
    return result


def review(*, intent, reader, profile, **pins):
    """Same sealed interface as claim_audit plus the independent profile commitment."""
    try:
        return _review(deepcopy(intent), reader, profile, deepcopy(pins))
    except Exception:
        pass
    raise ValueError("private distance profile rejected")
