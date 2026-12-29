"""Independent direct enumeration of the resampling and of all allowed placements."""

from copy import deepcopy
import math

import numpy as np
import pytest
from evaluation import decision
from evaluation.tests.test_decision import training
from distance_review import design as d, intervals as stats
from distance_review.review import _analysis, _clocks

SHAPE = (2, 2, 3, 2, 5, 20)


def test_full_grid_replacement_and_unrelated_distances():
    n = 524288
    query = n - 40
    positions = []
    for start in range(16, n - 192, 16):
        gap = query - (start + 12)
        if gap <= 262144:
            continue
        revision = start + 16 * ((query - start) // 32)
        latest = query - (revision + 12)
        other = query - (start + 28)
        bucket = 10 * gap // n
        assert d.limits(bucket)[0] <= gap <= d.limits(bucket)[1]
        assert d.placement(gap, latest, bucket) == (gap, latest, other)
        positions.append((gap, latest, other))
    assert d.geometry() == dict(
        possible_original_gaps=16380,
        legal_ranges=dict(
            original=[262156, 524220], replacement=[131084, 262108], unrelated=[262140, 524204]
        ),
        legal_remote_replacements=0,
        legal_unrelated_outside_far=1,
    )
    assert len(positions) == 16380 and sum(r[2] <= 262144 for r in positions) == 1
    assert d.limits(5)[0] == 262145
    for bucket in range(5, 10):
        lo, hi = d.limits(bucket)
        assert d.depth(lo) == d.depth(hi) == bucket
        assert any(d.depth(g) == bucket and d.depth(u) == bucket - 1 for g, _, u in positions)


@pytest.mark.parametrize(
    "values",
    [
        (262144, 131084, 5),
        (262157, 131084, 5),
        (262156, 262156, 5),
        (524236, 262124, 9),
        (262156, 131084, 6),
        (262156, 131084, 5.0),
    ],
)
def test_reject_bad_placement(values):
    with pytest.raises(ValueError):
        d.placement(*values)


def test_literal_shared_seed_document_resampling():
    raw = np.random.default_rng(17).integers(-1, 2, SHAPE, dtype=np.int8)
    draws, seed = 39, 1024
    actual = stats._crossed(raw, draws=draws, seed=seed)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(3, size=(draws, 3))
    expected = np.empty((draws, 2, 2, 2, 5))
    for language in range(2):
        for depth in range(5):
            docs = rng.integers(20, size=(draws, 20))
            rows = raw[:, :, :, language, depth, :]
            for i in range(draws):
                sample = rows[:, :, seeds[i], :][:, :, :, docs[i]]
                expected[i, :, :, language, depth] = sample.mean(axis=(2, 3))
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual[:, 0, 0, 0, 0], actual[:, 1, 0, 0, 0])
    raw[:, 1] = raw[:, 0]
    raw[1] = raw[0]
    same = stats._crossed(raw, draws=draws, seed=seed)
    np.testing.assert_array_equal(same[:, 0], same[:, 1])
    np.testing.assert_array_equal(same[:, :, 0], same[:, :, 1])


def test_simultaneous_deviation_uses_candidate_and_gain_for_both_bases():
    estimates = np.arange(2 * 3 * 2 * 5, dtype=float).reshape(2, 3, 2, 5)
    replicates = np.repeat(estimates[None], 100, axis=0)
    replicates[:, :, 1] += 20  # the unpaired control is outside the family
    replicates[:, 0, 0, 1, 0] += 0.5
    replicates[:7, 1, 2, 0, 4] += 0.75
    replicates[:4, 1, 0, 0, 3] += 1
    replicates[:, 0, 2, 1, 1] -= 5
    radius, _ = stats._intervals(estimates, replicates)
    assert radius == 0.75
    replicates[:10, 0, 0, 1, 0] += 0.5
    assert stats._intervals(estimates, replicates)[0] == 1


def test_absolute_recovery_can_coexist_with_negative_paired_gain():
    net = np.ones(SHAPE, dtype=np.int8)
    net[:, 0, :, :, :, :5] = 0
    net[1, 0, :, 0, 4, :] = -1
    meta, summary = stats.summarize(net)
    assert meta["simultaneous_cells"] == 40 and meta["max_deviation"] > 0
    row = summary["positions"]["english"]["by_original_depth"][0]
    assert row["candidate"]["estimate"] == 0.75
    assert row["paired_gain"]["estimate"] == -0.25
    assert row["paired_gain"]["ci95"][1] < 0
    assert "conditional_document_lower" not in row["control"]
    assert row["candidate"]["conditional_document_lower"] == pytest.approx(
        0.75 - 2 * math.sqrt(math.log(40 / 0.05) / 40)
    )
    row = summary["gpu_hours"]["english"]["by_original_depth"][-1]
    assert row["paired_gain"]["constant_draws"]
    assert row["candidate"]["simultaneous_bootstrap_lower"] == -1
    assert row["paired_gain"]["conditional_document_lower"] == -2


def test_unregistered_grids_rejected():
    for invalid in (
        np.zeros((2, 2), dtype=int),
        np.zeros(SHAPE),
        np.zeros(SHAPE, dtype=np.int8)[:, :, :2],
        np.full(SHAPE, 2, dtype=np.int8),
        np.zeros(SHAPE, dtype=np.int8)[..., :19],
    ):
        with pytest.raises(ValueError):
            stats.summarize(invalid)


def _panel():
    rows = []
    for language in d.LANGUAGES:
        for depth in d.DEPTHS:
            lo = d.limits(depth)[0]
            # One key in each depth moves across a boundary in the unrelated branch.
            for i in range(20):
                gap = lo + (12 - lo) % 16 + 16 * i
                latest = gap - 16 * ((gap + 12) // 32)
                tag = f"{language}-{depth}-{i:02d}"
                rows.append(
                    dict(
                        domain=language,
                        depth=depth,
                        span=d.WIDTH,
                        source=tag,
                        families="family-" + tag,
                        prompt="prompt-" + tag,
                        seed=len(rows),
                        gap=gap,
                        latest_gap=latest,
                        **dict.fromkeys(d.ORDER, 0),
                    )
                )
    return {
        basis: [
            dict(
                seed=seed,
                candidate=dict(memory=deepcopy(rows)),
                control=dict(memory=deepcopy(list(reversed(rows)))),
            )
            for seed in decision.SEEDS["confirmation"]
        ]
        for basis in d.BUDGETS
    }


def test_actual_bins_reassign_unrelated_and_never_count_remote_updates():
    bits, gaps = d.alignment(_panel(), decision.SEEDS["confirmation"])
    assert bits.shape == (*SHAPE, len(d.ORDER))
    values = bits[0, :, :, 0]
    values[0, ..., d.ORDER.index("latest")] = 1
    values[0, ..., d.ORDER.index("unrelated")] = 1
    values[1, ..., d.ORDER.index("unrelated_before")] = 1
    profile = d.interventions(values, gaps[0])
    assert profile["replacement"]["remote"]["documents"] == 0
    assert profile["replacement"]["closer"]["documents"] == 100
    assert profile["original"]["remote"]["documents"] == 100
    other = profile["unrelated"]
    assert other["remote"]["documents"] == 99
    assert other["closer"]["documents"] == 1
    assert other["closer"]["counts"] == dict.fromkeys(d.ROLES)
    assert other["by_actual_depth"][4]["pointwise_intervention"] is None
    assert other["by_actual_depth"][-1]["documents"] == 19
    assert other["remote"]["counts"]["candidate"]["preservation_rate"] is None
    assert other["remote"]["counts"]["control"]["lost"] == 3 * 99
    assert other["by_actual_depth"][5]["pointwise_intervention"]["paired"]["estimate"] == 2


@pytest.mark.parametrize(
    "key", ["families", "prompt", "source", "gap", "seed", "latest", "first", "rows", "seed_order"]
)
def test_reused_shifted_or_invalid_rows_rejected(key):
    comparisons = _panel()
    pair = comparisons["gpu_hours"][-1]
    rows = pair["control"]["memory"]
    if key == "rows":
        rows.pop()
    elif key == "seed_order":
        comparisons["gpu_hours"].reverse()
    elif key in ("families", "source", "prompt"):
        rows[0][key] = rows[1][key]
    elif key == "latest":
        rows[0].update(latest=1, stale=1)
    elif key == "first":
        rows[0][key] = True
    else:
        rows[0][key] += 16
    with pytest.raises(ValueError):
        d.alignment(comparisons, decision.SEEDS["confirmation"])


def _clocks_input(stage="transfer", cost_step=None, cost_hours=(100.1, 101.0)):
    lock = dict(
        stage=stage,
        bands=[0, 0.5, 1],
        trainer_hours=100.0,
        hour_tolerance=0.02,
        clock="trainer_h100_hours",
    )
    matching = dict(
        positions=True,
        gpu_hours=True,
        all_boundaries_passed=True,
        within_cost_target=True,
        matched_524k_exposure=True,
    )
    comparisons = {}
    for basis in d.BUDGETS:
        rows = []
        for seed in decision.SEEDS[stage]:
            step = (
                (cost_step or len(decision.STEPS) - 3)
                if basis == "gpu_hours"
                else len(decision.STEPS)
            )
            a, b = cost_hours if basis == "gpu_hours" else (110, 120)
            rows.append(
                dict(
                    seed=seed,
                    candidate=dict(training=training(True, seed, step, a)),
                    control=dict(training=training(False, seed, step, b)),
                )
            )
        comparisons[basis] = rows
    return comparisons, lock, matching


def test_report_actual_divergence_and_exposure_on_both_clocks():
    comparisons, lock, matching = _clocks_input()
    # Allow an earlier cost checkpoint in the same band. Final positions stay matched.
    comparisons["gpu_hours"][0]["control"]["training"] = training(
        False, 45, len(decision.STEPS) - 4, 101.0
    )
    result = _clocks(comparisons, lock, matching)
    assert result["max_overshoot"] == pytest.approx(0.01)
    costs = result["paired_in_seed_order"]
    assert costs["positions"][0]["relative_positions"] == 0
    assert costs["positions"][0]["relative_hours"] == pytest.approx(10 / 110)
    assert costs["gpu_hours"][0]["relative_hours"] == pytest.approx(0.9 / 100.1)
    assert costs["gpu_hours"][0]["relative_positions"] > 0
    assert costs["gpu_hours"][0]["positions_at_524288"] == [125 * 16 * 524288, 124 * 16 * 524288]


@pytest.mark.parametrize(
    "reason", ["boundary", "unexposed", "overshoot", "unequal", "stratum", "positions"]
)
def test_failed_cost_or_stage_check_withholds_comparisons(reason):
    comps, lock, match = _clocks_input()
    if reason == "boundary":
        match["all_boundaries_passed"] = False
    elif reason == "unexposed":
        comps, lock, match = _clocks_input(cost_step=len(decision.STEPS) - 128)
        match["matched_524k_exposure"] = False
    elif reason in ("overshoot", "unequal"):
        hrs = (103, 103) if reason == "overshoot" else (100, 104)
        comps, lock, match = _clocks_input(cost_hours=hrs)
        match["within_cost_target"] = False
        match["gpu_hours"] = reason == "overshoot"
    elif reason == "stratum":
        comps["gpu_hours"][0]["candidate"]["training"] = training(
            True, 45, len(decision.STEPS) - 65, 100.0
        )
        match["gpu_hours"] = False
    else:
        comps["positions"][0]["candidate"]["training"] = training(
            True, 45, len(decision.STEPS) - 1, 110.0
        )
        match["positions"] = False
    verified = dict(fixture=True, stage="transfer", interval="documents only", matching=match)
    out = _analysis(comps, lock, verified)
    assert out["diagnostics"] is None and out["status"] == "distance_comparison_withheld"


def test_reused_training_traces_and_falsified_check_rejected():
    comps, lock, match = _clocks_input("confirmation")
    other = comps["positions"][0]["control"]["training"]["cost_trace"]
    for pairs in comps.values():
        pairs[-1]["candidate"]["training"]["cost_trace"] = other
    with pytest.raises(ValueError, match="reused independent"):
        _clocks(comps, lock, match)
    comps, lock, match = _clocks_input(cost_hours=(104, 104))
    with pytest.raises(ValueError, match="inconsistent clock"):
        _clocks(comps, lock, match)
