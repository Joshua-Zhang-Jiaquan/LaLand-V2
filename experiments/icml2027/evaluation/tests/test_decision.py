import numpy as np
import pytest

from data import TOKENIZER
from evaluate import DOMAINS
from evaluation import decision as ev, long_context as long


def training(candidate, seed=42, step=len(ev.STEPS), hours=100.0):
    return dict(
        seed=seed,
        step=step,
        hours=hours,
        parameters=200000000,
        world=8,
        precision="bf16",
        positions=ev.exposure(step)["positions"],
        rounds=2 if candidate else 1,
        decoder="diffusion",
        executed_flops=1.2e19 if candidate else 1.1e19,
        checkpoint=long.digest([candidate, seed, step]),
        inventory=long.digest("training"),
        order=long.digest(["order", seed]),
        variant=long.digest(["variant", candidate]),
        cost_trace=long.digest(["cost", candidate, seed]),
    )


def test_exposure_and_cost_tolerances():
    assert ev.exposure(len(ev.STEPS))["positions"] == 10**10
    assert ev.exposure(8834)["positions"] == 4631035904 + 254976
    a = training(True)
    b = training(False, hours=102.0)
    bands = [0, 0.25, 0.5, 0.75, 1]

    def compare(x, y):
        return ev.training_match(x, y, "gpu_hours", bands)

    assert compare(a, b)["matched"] and compare(b | dict(rounds=2), a | dict(rounds=1))["matched"]
    assert not compare(a, b | dict(hours=102.0001))["matched"]
    assert not compare(a, training(False, step=8834))["checks"]["same_stage"]
    assert not compare(a, training(False, step=len(ev.STEPS) - 64))["checks"]["exposure_stratum"]
    assert ev.training_match(a, b | dict(hours=130.0), "positions", bands)["matched"]
    with pytest.raises(ValueError):
        compare(a, b | dict(order="a" * 64))
    with pytest.raises(ValueError):
        compare(a, b | dict(positions=123))
    with pytest.raises(ValueError):
        ev.training_match(a, b, "gpu_hours", [0, 1], 0.03)


def test_stratified_crossed_bootstrap():
    # One positive and nine zero documents in unequal-sized strata. Equal stratum
    # weighting yields 50%, and shared draws preserve exact proportionality.
    x = np.array([[1.0, 0.0]] + [[0.0, 0.0]] * 9)
    a = ev.paired(np.stack([x] * 3), ["a"] + ["b"] * 9, draws=100)
    assert a["estimate"] == 0.5 and a["ci95"] == [0.5, 0.5]
    rng = np.random.default_rng(1)
    control = rng.uniform(1, 10, (3, 26))
    paired = np.stack([0.98 * control, control], -1)
    relative = ev.paired(paired, ["x"] * 26, relative=True, draws=100)
    assert relative["ci95"] == pytest.approx([0.02, 0.02])
    # Repeated seeds with identical responses do not shrink uncertainty over documents.
    one = ev.paired(x[None], ["x"] * 10, draws=4000)
    repeated = ev.paired(np.stack([x] * 3), ["x"] * 10, draws=4000)
    assert repeated["ci95"] == pytest.approx(one["ci95"], abs=0.01)


def test_holm_requires_the_registered_family():
    assert ev.holm(dict(a=0.01, b=0.03, c=0.04), ["a", "b", "c"]) == pytest.approx(
        dict(a=0.03, b=0.06, c=0.06)
    )
    with pytest.raises(ValueError):
        ev.holm({"a": 0.01}, ["a", "b"])
    with pytest.raises(ValueError):
        ev.holm({"a": float("nan")}, ["a"])


def fixture():
    # Metadata and scalar metrics only. No benchmark case or held-out text.
    rows = []
    values = []
    for d in long.LANGUAGES:
        for n in long.CAPS:
            for i in range(200):
                uid = [d, n, i]
                depth = i // 20
                rows.append(
                    dict(
                        span=n,
                        depth=depth,
                        domain=d,
                        source=long.digest(uid),
                        seed=i,
                        families=long.digest(["members", uid]),
                        split="confirmation",
                        kind="constructed",
                    )
                )
                gap = n * (2 * depth + 1) // 20
                r = dict(
                    **rows[-1],
                    **dict.fromkeys(long.FIELDS, 0),
                    first_nll=1.0,
                    region_metric="coarse_top4",
                    prompt=long.digest(["prompt", uid]),
                    gap=gap,
                    latest_gap=gap // 2,
                )
                values.append(dict(r, retained=1, region_hit=1, hit=1, exact=1))
    manifest = dict(
        protocol=long.VERSION,
        split="confirmation",
        tokenizer=TOKENIZER,
        kind="constructed",
        audit=long.digest("mock audit"),
        rows=rows,
    )
    manifest["sha256"] = long.digest(manifest)
    lang = [
        dict(
            domain=d,
            source=long.digest([d, i]),
            family=long.digest([d, i, "family"]),
            suffix=long.digest([d, i, "suffix"]),
            span=16384,
            tokens=256,
            bytes=512,
            long={"nll": 1.98},
            short={"nll": 2.0, "masked": 2.1},
        )
        for d in DOMAINS
        for i in range(4)
    ]
    lock = dict(
        protocol="paired-v1",
        stage="confirmation",
        language=ev.language_inventory(lang),
        memory=manifest["sha256"],
        secondary=["goal"],
        inventory=long.digest("training"),
        candidate=training(True)["variant"],
        control=training(False)["variant"],
        bands=[0, 0.5, 1],
        hour_tolerance=0.02,
    )

    def arm(candidate, seed):
        m = training(candidate, seed)
        return dict(
            training=m,
            checkpoint=m["checkpoint"],
            split="confirmation",
            protocol=long.digest(lock),
            language=(
                lang
                if candidate
                else [dict(r, long={"nll": 2.0}, short=dict(r["short"])) for r in lang]
            ),
            memory=values if candidate else [dict(r, exact=0) for r in values],
        )

    pairs = [dict(seed=s, candidate=arm(True, s), control=arm(False, s)) for s in (42, 43, 44)]
    return dict(positions=pairs, gpu_hours=pairs), dict(
        lock=lock, manifest=manifest, expected_sha256=long.digest(lock)
    )


def test_full_decision_protocol_and_independent_subset():
    pairs, kwargs = fixture()
    result = ev.review(pairs, **kwargs)
    primary = result["comparisons"]["gpu_hours"]
    assert all(primary["evidence"].values()) and result["review_required"]
    assert primary["causal_relative_gain"]["estimate"] == pytest.approx(0.01)
    assert primary["languages"]["chinese"]["far"]["candidate"]["ci95"] == [1.0, 1.0]
    assert result["secondary_pending"] and "promote" not in result
    pairs["positions"][0]["candidate"]["language"][0]["short"]["masked"] = 3.0
    for r in pairs["positions"][0]["candidate"]["memory"]:
        if r["domain"] == "chinese" and r["gap"] > 262144:
            r["exact"] = 0
    report = ev.review(pairs, **kwargs)
    flags = report["comparisons"]["gpu_hours"]["evidence"]
    assert not flags["short_language"] and not flags["far_recovery"]
    assert flags["net_recovery"] and flags["causal_gain"]


def test_lock_and_dropped_seed_failure():
    pairs, kwargs = fixture()
    with pytest.raises(ValueError):
        ev.review(pairs, **{**kwargs, "expected_sha256": "a" * 64})
    pairs["positions"].pop()
    with pytest.raises(ValueError):
        ev.review(pairs, **kwargs)
