"""Offline lock, receipt, privacy and statistical regressions on synthetic records."""

from copy import deepcopy
import json
import re

import numpy as np
import pytest

from benchmark_adapters.render import LONG, canonical, digest as sha256
from benchmark_review.preflight import checkpoint_pin
from benchmark_review.paired import summarize
from benchmark_review.review import review
from .synthetic import CANARY, make, reader, repin


def replay(args, store):
    seen = []
    result = review(**args, reader=reader(store, seen))
    assert len(seen) == len(store) == len(set(seen))
    dump = json.dumps(result, allow_nan=False)
    assert CANARY not in dump and not re.search(r"[a-f0-9]{40,}", dump)
    assert "checkpoint" not in dump and "official" not in dump
    assert "cluster" not in dump and "source_id" not in dump
    return result


@pytest.mark.parametrize("suite", LONG)
def test_repeated_all_long_suites(suite):
    args, store = make(suite=suite)
    result = replay(args, store)
    assert result["scope"] == "diagnostic" and result["conditional_on_single_seed"]
    assert result["fixture"] and result["training_seeds"] == 1
    assert len(result["macro"]) == 4 and result["draws"] == 10000
    for pair in result["macro"]:
        for level in pair["levels"]:
            assert level["candidate"]["estimate"] == pytest.approx(4 / 6)
            assert level["gain"] == {"estimate": pytest.approx(1 / 3), "ci95": [-1, 1]}
        # Nonzero uncertainty at each length, exactly zero uncertainty for the
        # difference of *identical paired* curves under shared document draws.
        assert pair["change_in_gain"] == {"estimate": 0, "ci95": [0, 0]}


def test_confirmation_handoff_and_three_seed_shared_reference():
    args, store = make(stage="confirmation", languages=("en", "zh"), external=True)
    result = replay(args, store)
    assert result["training_seeds"] == 3 and not result["conditional_on_single_seed"]
    assert len(store) == 2 * 2 * 2 * (2 * 3 + 1)
    assert result["metric"] == "external_normalized_credit"
    assert [x["language"] for x in result["by_language"]] == ["en", "zh"]
    gains = {row["comparator"]: row["levels"][0]["gain"]["estimate"] for row in result["macro"]}
    assert gains == {"hybrid": pytest.approx(1 / 18), "qwen": pytest.approx(1 / 9)}
    assert replay(args, store) == result
    args["handoff"]["selected"]["control"] = "0" * 64
    rejected_unopened(args)


def test_disjoint_draws_and_illegal_cluster_reuse():
    args, store = make(pairing="disjoint")
    result = replay(args, store)
    contrast = result["macro"][0]["change_in_gain"]
    assert contrast["estimate"] == 0 and contrast["ci95"][0] < 0 < contrast["ci95"][1]
    args, store = make()
    args["intent"]["pairing"] = "disjoint"
    repin(args)
    rejected_unopened(args)
    args, store = make(pairing="disjoint", drift="partial")
    with pytest.raises(ValueError, match="private benchmark"):
        replay(args, store)


def test_macro_weights_languages_then_tasks_then_items():
    intent = dict(
        caps=[1024], pairing="same_sources", strata=[dict(language=l) for l in ("en", "zh", "en")]
    )
    groups = []
    for n, a in [(10, 1.0), (3, 0.0), (100, 0.0)]:
        totals = np.zeros((n, 1, 1, 2))
        totals[:, 0, 0, 0] = a
        groups.append((np.ones(n), totals))
    result = summarize(groups, intent=intent, roles=("candidate", "hybrid"), batches=(1,), nseeds=1)
    row = result["macro"][0]
    assert row["levels"][0]["gain"] == {"estimate": 0.25, "ci95": [0.25, 0.25]}
    assert row["change_in_gain"] is None


@pytest.mark.parametrize("drift", ("source", "cluster", "target"))
def test_same_source_requires_identical_target_and_cluster_even_with_fresh_commitments(drift):
    args, store = make(drift=drift)
    rejected_unopened(args)
    # A false map can pass the metadata gate, but private reconciliation catches it.
    args["panel"]["sampling"][1] = args["panel"]["sampling"][0]
    repin(args)
    with pytest.raises(ValueError, match="private benchmark"):
        replay(args, store)


def rejected_unopened(args):
    seen = []

    def forbidden(*address):
        seen.append(address)
        raise AssertionError("should be unreachable")

    with pytest.raises(ValueError, match="before any private access"):
        review(**args, reader=forbidden)
    assert seen == []


def approve_fixture(args):
    """Simulate an independent roster approval for structural checks only."""
    panel = args["panel"]
    args["checkpoints"] = checkpoint_pin(args["intent"], panel["training_review"], panel["models"])


def test_untrusted_digests_and_missing_end_cells_never_open_readers():
    original, _ = make(stage="confirmation")
    for key in ("registered", "checkpoints", "locked", "expected"):
        args = deepcopy(original)
        args[key] = "f" * 64
        rejected_unopened(args)
    for edit in (
        lambda a: a["panel"]["exports"].pop(),
        lambda a: a["panel"]["models"].pop("44"),
        lambda a: a["panel"]["models"]["43"].pop("qwen"),
        lambda a: a["panel"]["models"]["43"]["candidate"]["training"].update(run_id="wrong"),
        lambda a: a["panel"]["models"]["44"]["hybrid"]["training"].update(seed=42),
        lambda a: a["panel"]["models"]["42"]["hybrid"]["training"].update(hours=104),
        lambda a: a["panel"]["models"]["44"]["hybrid"].update(checkpoint="e" * 64),
        lambda a: a["panel"]["exports"][-1].pop(a["upstream"]["tokenizer"]),
        lambda a: a["panel"]["exports"][-1][a["upstream"]["tokenizer"]].update(count=1),
        lambda a: a["intent"].update(minimum_clusters=4),
        lambda a: a["intent"].update(caps=[2048, 1024]),
        lambda a: a["intent"].update(caps=[1024, 1024]),
        lambda a: a["intent"].update(caps=[1024]),
        lambda a: a["intent"].update(analysis="0" * 64),
        lambda a: a["intent"].update(controls={"hybrid": "a" * 64}),
        lambda a: a["intent"].update(track="post"),
        lambda a: a["intent"].update(kind="external"),
        lambda a: a["upstream"].update(prompts="1" * 64),
        lambda a: a["upstream"].update(selection="0" * 64),
        lambda a: a["evidence"]["cells"].popitem(),
        lambda a: a["evidence"]["cells"].update(extra={}),
    ):
        args = deepcopy(original)
        args["intent"]["basis"] = "gpu_hours"
        edit(args)
        repin(args)
        approve_fixture(args)
        rejected_unopened(args)


def test_late_wrong_release_and_non_authorizing_metadata_never_open_earlier_cases():
    original, _ = make()
    for index in range(3):
        args = deepcopy(original)
        registry = json.loads(args["registry"])
        if index == 0:
            registry["state"] = "metadata"
        elif index == 1:
            registry["suites"][-1]["protocol"]["targets_sha256"] = "1" * 64
        else:
            registry["suites"][-1]["protocol"]["reference_tokenizer_sha256"] = "1" * 64
        args["registry"] = canonical(registry)
        args["panel"]["registry"] = sha256(args["registry"])
        repin(args)
        rejected_unopened(args)
    args = deepcopy(original)
    args["handoff"]["approved_for_transfer"] = False
    rejected_unopened(args)


def test_private_stream_or_attestation_tamper_fails_without_identifiers():
    args, store = make(external=True)
    for name in ("requests", "targets", "official_bytes", "prediction", "grade"):
        args2, data = deepcopy((args, store))
        address = list(data)[-1]
        if name == "prediction":
            data[address][name]["predictions"][0]["text"] = CANARY + " tampered"
        elif name == "grade":
            list(args2["evidence"]["cells"].values())[-1]["grade_sha256"] = "9" * 64
            repin(args2)
        else:
            data[address][name] += CANARY.encode()
        with pytest.raises(ValueError, match="^private benchmark replay rejected$"):
            replay(args2, data)

    def failing_reader(*args):
        raise RuntimeError(CANARY)

    with pytest.raises(ValueError, match="^private benchmark replay rejected$") as failure:
        review(**args, reader=failing_reader)
    assert failure.value.__context__ is None


def test_matched_cost_validates_all_seeds_and_tolerance():
    args, store = make(stage="confirmation", caps=(2048,))
    args["intent"]["basis"] = "gpu_hours"
    repin(args)
    approve_fixture(args)
    result = replay(args, store)
    assert result["basis"] == "gpu_hours"
    assert result["by_language"][0]["sample_sizes"] == [
        dict(native_prompt_cap=2048, items=6, independent_units=3)
    ]
    args["panel"]["models"]["44"]["hybrid"]["training"]["hours"] = 102.01
    repin(args)
    approve_fixture(args)
    rejected_unopened(args)


def test_seed_uncertainty_does_not_independently_resample_paired_roles():
    intent = dict(caps=[1024], pairing="same_sources", strata=[dict(language="en")])
    totals = np.ones((4, 3, 1, 2))
    totals[:, 1, :, :] = 0
    result = summarize(
        [(np.ones(4), totals)], intent=intent, roles=("candidate", "hybrid"), batches=(1,), nseeds=3
    )
    row = result["macro"][0]["levels"][0]
    assert row["candidate"]["ci95"] == [0.0, 1.0]
    assert row["gain"] == dict(estimate=0, ci95=[0.0, 0.0])


def test_post_track_has_one_recipe_for_all_internal_roles_and_seeds():
    args, store = make(stage="confirmation", track="post", caps=(1024,))
    result = replay(args, store)
    assert result["track"] == "post"
    for role in ("candidate", "hybrid"):
        args["panel"]["models"]["44"][role]["post_training"]["tokens"] += 1
    repin(args)
    approve_fixture(args)
    rejected_unopened(args)


@pytest.mark.parametrize(
    "change",
    ("checkpoint", "cost_trace", "hour", "executed_flops", "training_review", "basis", "post"),
)
def test_relocking_panel_cannot_replace_the_training_roster(change):
    from benchmark_review.preflight import preflight

    args, _ = make(stage="confirmation", track="post" if change == "post" else "base", caps=(1024,))
    role = args["panel"]["models"]["44"]["hybrid"]
    training = role["training"]
    if change == "checkpoint":
        training["checkpoint"] = role["checkpoint"] = "c" * 64
    elif change == "cost_trace":
        training["cost_trace"] = "d" * 64
    elif change == "hour":
        training["hours"] += 0.001
    elif change == "executed_flops":
        training["executed_flops"] *= 1.00001
    elif change == "training_review":
        args["panel"]["training_review"] = "b" * 64
    elif change == "basis":
        args["intent"]["basis"] = "gpu_hours"
    else:
        role["checkpoint"] = "e" * 64
    repin(args)
    rejected_unopened(args)
    # Prove each substitution is structurally admissible if the out-of-band
    # review is replaced too. No private stream or scoring is needed.
    approve_fixture(args)
    seeds, _, _ = preflight(**{k: v for k, v in args.items() if k not in ("evidence", "expected")})
    assert tuple(seeds) == (42, 43, 44)
