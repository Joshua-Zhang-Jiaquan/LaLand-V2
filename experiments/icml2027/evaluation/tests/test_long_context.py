import copy
import numpy as np
import pytest
import torch

import model
from evaluation import capacity, long_context as long
from evaluation.inference import prefill, read


def synthetic_inventory():
    return [
        dict(
            domain=d,
            span=span,
            source=long.digest([d, span, i]),
            members=[long.digest(["family", d, span, i])],
        )
        for d in long.LANGUAGES
        for span in long.CAPS
        for i in range(200)
    ]


def test_metadata_only_design_and_duplicate_rejection():
    docs = synthetic_inventory()
    args = dict(kind="constructed", split="development", audit_sha256="a" * 64)
    manifest = long.schedule(docs, **args)
    assert long.schedule(docs[::-1], **args) == manifest
    with pytest.raises(ValueError):
        long.schedule(docs, **{**args, "split": "confirmation"})
    with pytest.raises(ValueError):
        long.schedule(docs, expected="0" * 64, **args)
    duplicate = copy.deepcopy(docs)
    duplicate[-1]["members"] = duplicate[0]["members"]
    with pytest.raises(ValueError):
        long.schedule(duplicate, **args)
    rows = []
    for r in manifest["rows"]:
        gap = r["span"] * (2 * r["depth"] + 1) // 20
        row = dict(
            **r,
            **dict.fromkeys(long.FIELDS, 0),
            region_metric="coarse_top4",
            first_nll=1.0,
            gap=gap,
            latest_gap=gap // 2,
            prompt=long.digest([r["source"]]),
        )
        row.update(retained=1, region_hit=1, hit=1, exact=1)
        rows.append(row)
    report = long.aggregate(rows[::-1], manifest)
    assert report["overall"]["net_exact"] == 1
    assert report["languages"]["english"]["far"]["n"] == 100
    assert report["languages"]["chinese"]["far"]["min_gap"] > 262144
    with pytest.raises(ValueError):
        long.aggregate(rows[1:] + [rows[-1]], manifest)
    rows[12]["hit"] = 2
    with pytest.raises(ValueError):
        long.aggregate(rows, manifest)


def spec(doc, depth):
    return dict(depth=depth, seed=125, span=len(doc), source=long._digest(doc), domain="english")


def test_placements_and_no_answer_leakage():
    rng = np.random.default_rng(51)
    doc = rng.integers(0, 96, 16384, dtype="<u4")
    for i in range(10):
        prompts, answers, p, later = long.construct(doc, spec(doc, i))
        assert prompts.shape == (5, len(doc) - 32)
        assert (len(doc) - 40 - p - 12) * 10 // len(doc) == i
        assert np.array_equal(prompts[0, p + 8 : p + 12], answers[0])
        assert np.array_equal(prompts[1, p : p + 12], doc[p : p + 12])
        assert answers[0].tobytes() not in prompts[1].tobytes()
        assert np.array_equal(prompts[2, later + 8 : later + 12], answers[2])
        assert np.array_equal(prompts[3, -8:], prompts[4, -8:])
        assert np.array_equal(prompts[4, p + 24 : p + 28], answers[4])
        # Arithmetic proof of distance strata only. No 524K input is loaded.
        index, _ = long._placement(524288, i, rng)
        assert (524288 - 40 - index - 12 > 262144) == (i >= 5)
    with pytest.raises(ValueError):
        long.construct(doc, {**spec(doc, 1), "source": "0" * 64})


@torch.inference_mode()
@pytest.mark.parametrize(
    "options",
    [None, {"memory": "gated", "retrieval": "indexed", "refinement": "deterministic", "rounds": 2}],
)
def test_branches_equal_independent_prefix_passes(options):
    torch.manual_seed(25)
    if options is None:
        m = model.LaLaLanD(model.tiny(True))
    else:
        arch = pytest.importorskip("architecture")
        m = arch.build_model(arch.preset("tiny", **options))
    m.eval()
    doc = np.random.default_rng(13).integers(96, size=12288, dtype="<u4")
    row = spec(doc, 6)
    prompts, answers, p, later = long.construct(doc, row)
    for prompt, ctx in zip(prompts, long._branches(m, prompts, p, later, row["seed"]), strict=True):
        fresh = prefill(m, long._tensor(m, prompt[None]), row["seed"])
        actual, _, pages, _, _ = read(m, ctx)
        expected, _, reference, _, _ = read(m, fresh)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(pages, reference)
    result = long.evaluate_trial(m, doc, row)
    assert result["first_nll"] > 0 and result["gap"] > result["latest_gap"]


def test_same_suffix_and_annotated_removal():
    doc = np.arange(16384, dtype="<u4")
    replacement = np.zeros(128, dtype="<u4")
    modes = long.context_controls(doc, 125, [(1024, 1152, replacement)])
    assert all(np.array_equal(x[-4096:], doc[-4096:]) for x in modes.values())
    assert not np.array_equal(modes["shuffled"], doc)
    assert np.array_equal(np.sort(modes["shuffled"]), doc)
    assert modes["removed"][1024:1152].sum() == 0
    assert "removed" not in long.context_controls(doc, 125)
    with pytest.raises(ValueError):
        long.context_controls(doc, 125, [(15000, 15128, replacement)])


def test_capacity_avoids_double_counting_and_holds_back_unknown_shards():
    shards = [
        {**{str(n): k * (5 - i) for i, n in enumerate(long.CAPS)}, "short_positions": 100 * k}
        for k in [5, 1, 2]
    ]
    summary = capacity.summarize_shards(shards, 1)
    assert summary["short_positions"] == 300
    assert summary["natural_eligible_by_minimum_length"]["16384"] == 15
    assert sum(summary["natural_disjoint_capacity"].values()) == 15
    assert all(x == 3 for x in summary["natural_disjoint_capacity"].values())
    assert summary["metadata_sufficient"] is False
    assert summary["constructed_target"] == 199884800


def test_private_allocation_is_deterministic_and_disjoint():
    lengths = [16383] * 100 + [131072, 32768, 524288]
    docs = [
        dict(
            domain=lang,
            length=length,
            source=long.digest([lang, i]),
            family=long.digest(["f", lang, i]),
        )
        for lang in long.LANGUAGES
        for i, length in enumerate(lengths)
    ]
    result = capacity.allocation(docs, audit_sha256="c" * 64, count=1)
    assert result == capacity.allocation(docs[::-1], audit_sha256="c" * 64, count=1)
    assert len(result["natural"]) == 6 and len(result["constructed"]) == 10
    assigned = [r["source"] for r in result["natural"]]
    for stream in result["constructed"]:
        assigned += [r["source"] for r in stream["parts"]]
        assert sum(r["take"] for r in stream["parts"]) == stream["span"]
    assert len(set(assigned)) == len(assigned)
    with pytest.raises(ValueError):
        capacity.allocation(docs + [docs[0]], audit_sha256="f" * 64, count=1)
    with pytest.raises(ValueError):
        capacity.allocation(docs, audit_sha256="a" * 64)
