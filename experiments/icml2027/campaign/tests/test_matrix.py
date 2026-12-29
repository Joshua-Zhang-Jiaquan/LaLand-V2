from collections import Counter
import itertools
import pytest
from campaign.matrix import (
    ANCHORS,
    DESIGN,
    TEACHER_DIGEST,
    catalog,
    check_objective,
    experiment,
    extend,
    qualification,
)
from ops.controller import validate_spec
from training.config import Recipe


def test_fixed_screen_inventory_and_parameter_envelope():
    cases = catalog("14-index")
    assert set(int(k[:2]) for k in cases) == set(range(7, 39))
    assert len(cases) + len(DESIGN) == 38
    counts = []
    for label, cfg in cases.items():
        if cfg.get("retrieval") == "lexical":
            # A separate kernel implementation is required before this reservation can launch.
            from architecture import preset

            try:
                preset(**cfg)
            except ValueError as error:
                assert "retrieval" in str(error)
                continue
        spec = experiment(label, cfg, "a1r1")
        counts.append(qualification(spec)["parameters"])
        upgraded = extend(spec)
        validate_spec(upgraded)
        assert Recipe(**upgraded["config"]).fixed() == Recipe(**spec["config"]).fixed()
        assert spec["config"]["steps"] == 512 and upgraded["config"]["steps"] == 2048
    assert min(counts) >= 199000000 and max(counts) / min(counts) < 1.02


def test_crossed_architecture_and_loop_depth():
    for anchor in ANCHORS:
        cases = catalog(anchor)
        arms = [anchor, "21-local"] + [k for k in cases if 25 <= int(k[:2]) <= 30]
        effects = Counter()
        for k in arms:
            cfg = cases[k]
            other = dict(cfg)
            key = other.pop("hierarchy"), other.pop("decoder"), other.pop("refinement", "none")
            effects[key] += 1
            assert other.pop("rounds", 1) == (1 if key[-1] == "none" else 2)
            assert other == {
                k: v for k, v in cases[anchor].items() if k not in ("hierarchy", "decoder")
            }
        assert effects == Counter(
            itertools.product([True, False], ["diffusion", "ar"], ["none", "deterministic"])
        )
        assert [cases[k]["rounds"] for k in ("31-one", "21-local", "32-four")] == [1, 2, 4]
        assert cases["33-untied"] == dict(cases["21-local"], tied=False)


def test_recipe_lineage_and_no_teacher_for_controls():
    arms = catalog("08-pointer")
    for key in ("08-pointer", "21-local", "23-latent", "34-dense"):
        cfg = arms[key]
        spec = experiment(key, cfg, "a1r1-w5", phase="transfer", size="1b", seed=45)
        assert qualification(spec)["parameters"] > 1e9
        assert spec["config"]["answer_weight"] == 0.05
        assert spec["config"]["steps"] == 11778
        if key == "23-latent":
            assert spec["config"]["teacher_sha256"] == TEACHER_DIGEST
            assert spec["config"]["architecture"]["teacher_dim"] == 640
        else:
            assert "teacher" not in spec
    with pytest.raises(ValueError, match="size or seed"):
        experiment("21-local", arms["21-local"], "a0r0", phase="transfer", seed=42)


def test_verify_selection():
    scores = {
        k: dict(
            eligible=True,
            net_count=0,
            linked_first_nll=2,
            block_start_nll=3,
            short_relative=dict(english=0, chinese=0, math=0, qa=0),
        )
        for k in DESIGN
    }
    result = dict(
        split="development",
        endpoint=512,
        positions=268435456,
        arms=scores,
        checkpoints={k: str(i) for i, k in enumerate(DESIGN)},
        eligible_order=sorted(DESIGN),
        objective="a0r0",
    )
    assert check_objective(result) == "a0r0"
    with pytest.raises(ValueError, match="ranking"):
        check_objective(dict(result, objective="a1r1"))
    scores["a0r0"]["short_relative"]["math"] = 0.021
    with pytest.raises(ValueError, match="gate"):
        check_objective(result)


def test_bounded_anchor_and_fallback_have_no_promotion_authority():
    from campaign.anchor import choose

    a, b, c = ANCHORS
    rows = {
        k: dict(eligible=True, net_count=0, linked_causal=5.0, causal=5.0, positions_per_second=1)
        for k in ANCHORS
    }
    rows[a]["net_count"] = 40
    rows[b]["linked_causal"] = 4.0
    assert choose(rows) == b
    rows[c]["net_count"] = 1
    assert choose(rows) == c
    rows[b]["eligible"] = rows[c]["eligible"] = False
    assert choose(rows) == a
    del rows[c]
    with pytest.raises(ValueError, match="incomplete"):
        choose(rows)
