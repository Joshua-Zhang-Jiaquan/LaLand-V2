"""Synthetic paired reads with known answer and evidence margins."""

import json

import numpy as np
import pytest

from binding_horizon.analysis import summarize


def _item(label, tokens, distances, exact):
    cells = {}
    far = sum(d > 4064 for d in distances)
    for j, name in enumerate(("FF", "RF", "FR", "RR")):
        hits = len(distances) - (far if name.endswith("R") else 0)
        cells[name] = dict(
            exact=exact[j],
            first=int(j % 2 == 0),
            causal_nll=1.0 + j + 2 * (tokens == 3) + (label == "removed") * (1 - 2 * (j == 1)),
            selected=hits,
            far_slots=far if name.endswith("F") else 0,
        )
        if label in ("update", "latest"):
            cells[name]["stale"] = 1 - exact[j]
    return dict(tokens=tokens, distances=distances, arms=cells)


def _panel():
    records = []
    for language in ("english", "chinese"):
        for j in range(16):
            rank, task = j // 4, ("span", "related", "math", "update")[j % 4]
            distances = [12000, 6000] if task in ("math", "related") else [12000]
            flags = (int(rank < 2), int(rank in (1, 2)), int(rank == 3), 0)
            answers = []
            for k in range(16):
                short = task == "math" and language == "english" and rank * 16 + k < 49
                answers.append(_item(task, 4 - short, distances.copy(), flags))
            records.append(
                dict(kind="linked", language=language, task=task, id=j + 20, answers=answers)
            )
    for language, split in (("english", 13), ("chinese", 16)):
        for j in range(20):
            depth = 4065 if j < split else 4064
            answers = [
                _item("original", 4, [depth], (1, int(j >= split), 0, 1)),
                _item("removed", 4, [], (int(j % 2 == 0), 0, 0, 0)),
                _item("latest", 4, [128], (0, 1, 0, 1)),
                _item("unrelated", 4, [256], (0, 0, 0, 1)),
                _item("source_shift", 4, [depth - 1], (1, 1, 0, 0)),
                _item("query_earlier", 4, [depth], (1, 0, 0, 0)),
            ]
            records.append(
                dict(kind="single", language=language, task="single", id=j, answers=answers)
            )
    return records


@pytest.fixture(scope="module")
def report():
    return summarize(_panel())


def test_primary_clusters_all_questions_and_keeps_transitions(report):
    ids = np.random.Generator(np.random.PCG64(20261230)).integers(0, 4, size=(10000, 8, 4))
    changes = np.array([-1, 0, 1, 0])[ids].mean(axis=(1, 2))
    assert report["primary"] == dict(
        gains=128,
        losses=128,
        ties=256,
        n=512,
        estimate=0.0,
        ci95=np.percentile(changes, [2.5, 97.5], method="linear").tolist(),
        sign="unresolved",
    )
    # Arithmetic answers vary in length. Rebuild pooled loss for every draw.
    short = np.array([16, 16, 16, 1])[ids[:, 2]].sum(axis=1)
    pooled = 1 + 6 * short / (2048 - short)
    loss = report["linked"]["overall"]["metrics"]["causal_nll"]["cells"]["FF"]
    assert loss["ci95"] == pytest.approx(np.quantile(pooled, [0.025, 0.975]).tolist())
    encoded = json.dumps(report, allow_nan=False)
    assert '"id":' not in encoded and '"answers":' not in encoded
    assert json.loads(encoded) == report


def test_linked_denominators_and_contrast_directions(report):
    linked = report["linked"]
    overall = linked["overall"]
    assert (overall["documents"], overall["queries"], overall["tokens"]) == (32, 512, 1999)
    coverage = overall["coverage"]
    assert (coverage["required"], coverage["far_required"]) == (768, 768)
    assert (coverage["min_distance"], coverage["max_distance"]) == (6000, 12000)
    assert coverage["cells"]["FF"]["complete"] == 512
    assert coverage["cells"]["RF"]["far_selected"] == 768
    assert coverage["cells"]["RR"]["selected"] == coverage["cells"]["FR"]["complete"] == 0
    metrics = overall["metrics"]
    assert metrics["causal_nll"]["cells"]["FF"]["estimate"] == pytest.approx(1 + 294 / 1999)
    assert metrics["causal_nll"]["contrasts"]["RF_minus_FF"]["ci95"] == [1.0, 1.0]
    assert metrics["first"]["contrasts"]["RF_minus_FF"]["losses"] == 512
    assert metrics["exact"]["contrasts"]["RR_minus_RF"]["estimate"] == -0.5
    assert metrics["exact"]["contrasts"]["RR_minus_FR"]["estimate"] == -0.25
    assert metrics["stale"]["cells"]["RF"]["n"] == 128
    assert metrics["stale"]["cells"]["RF"]["count"] == 64
    assert linked["languages"]["chinese"]["tokens"] == 1024
    assert linked["tasks"]["math"]["tokens"] == 463
    assert linked["by_language_task"]["english"]["math"]["tokens"] == 207


def test_depth_draws_pair_removal_to_original(report):
    single = report["single"]
    assert single["by_depth"]["far"]["original"]["queries"] == 29
    assert single["by_language_depth"]["english"]["recent"]["removed"]["queries"] == 7
    total = single["overall"]
    assert total["removed"]["coverage"]["min_distance"] is None
    assert total["removed"]["coverage"]["cells"]["FF"]["complete"] == 0
    assert total["source_shift"]["coverage"]["far_queries"] == 0
    assert total["query_earlier"]["coverage"]["far_queries"] == 29
    assert total["latest"]["metrics"]["stale"]["cells"]["FF"]["count"] == 40
    net = total["net"]["metrics"]
    assert net["causal_nll"]["contrasts"]["RF_minus_FF"]["estimate"] == 2.0
    expected = net["exact"]["contrasts"]["RF_minus_FF"]
    assert expected["estimate"] == -9 / 40
    assert "gains" not in expected
    rng = np.random.Generator(np.random.PCG64(20261230))
    changes = np.zeros(10000)
    for split in (13, 16):
        for begin, end in ((0, split), (split, 20)):
            size = end - begin
            ids = begin + rng.integers(0, size, size=(10000, size))
            changes += ((ids >= split).astype(int) - (ids % 2)).sum(axis=1)
    assert expected["ci95"] == np.quantile(changes / 40, [0.025, 0.975]).tolist()


def test_reject_corruption_before_resampling():
    for change in (
        lambda r: r.pop(),
        lambda r: r[0].update(id=r[1]["id"]),
        lambda r: r[2]["answers"][0].update(tokens=4),
        lambda r: r[1]["answers"][0].update(distances=[12000, 4096]),
        lambda r: r[0]["answers"][0]["arms"]["RF"].update(selected=0),
        lambda r: r[0]["answers"][0]["arms"]["RR"].update(selected=1, far_slots=1),
        lambda r: r[0]["answers"][0]["arms"]["FF"].update(first=True),
        lambda r: r[0]["answers"][0]["arms"]["RF"].update(causal_nll=float("nan")),
        lambda r: r[32]["answers"][1].update(distances=[100]),
        lambda r: r[32]["answers"][2]["arms"]["RF"].update(stale=1),
        lambda r: r[32]["answers"][2]["arms"]["FF"].pop("stale"),
    ):
        records = _panel()
        change(records)
        with pytest.raises(ValueError):
            summarize(records)
