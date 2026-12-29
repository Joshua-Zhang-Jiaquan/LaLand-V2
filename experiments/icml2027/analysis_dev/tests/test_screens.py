"""Only synthetic development counts are needed for these checks."""

from copy import deepcopy
import pytest
from analysis_dev.screens import DOMAINS, probe_delta, schedules
from campaign.matrix import ANCHORS, catalog


def panel():
    return [
        dict(
            domain=d,
            id=i,
            source=f"{d}{i}",
            gap=832 + i,
            span=16384,
            exact=0,
            removed=0,
            latest=0,
            unrelated=0,
            hit=0,
            region_hit=0,
        )
        for d in DOMAINS[:2]
        for i in range(20)
    ]


def test_schedule_no_missing_loops():
    for a in ANCHORS:
        pairs = schedules(a)
        assert len(set(pairs)) == len(pairs)
        assert {v for p in pairs for v in p} == {int(k[:2]) for k in catalog(a)}
        assert all(x != y for x, y in pairs)
        assert (21, int(a[:2])) in pairs
        assert (30, 29) in pairs and (28, 27) in pairs and (26, 25) in pairs


def test_resample_per_language_and_reorder():
    a, b = panel(), panel()
    for t in a[:20]:
        t["exact"] = 1
    for t in b:
        t["hit"] = None
        t["region_hit"] = None
    c = probe_delta(a, list(reversed(b)))
    assert c["exact"]["estimate"] == 0.5 and c["net"]["ci95"] == [0.5, 0.5]
    assert "hit" not in c and "region_hit" not in c
    for t in a[:20]:
        t["removed"] = 1
    assert probe_delta(a, b)["net"]["estimate"] == 0


@pytest.mark.parametrize("field", ["id", "source", "span", "exact", "gap", "latest", "domain"])
def test_origin_and_counter_corruption(field):
    base = panel()
    changed = deepcopy(base)
    changed[0][field] = 32
    with pytest.raises(ValueError):
        probe_delta(changed, base)


def test_annotation_hash_depends_on_router_supervision():
    from analysis_dev.screens import expected_annotation, LINKS

    models = catalog("17-lexical")
    assert expected_annotation(models["08-pointer"]) == LINKS
    assert expected_annotation(models["14-index"]) == LINKS
    for label in ("15-recent", "17-lexical", "21-local", "36-linear"):
        assert expected_annotation(models[label]) is None


def test_release_separation():
    from analysis_dev.screens import (
        screen_origin, LATENT_RELEASE, LATENT_ORIGIN, RELEASE, ORIGIN, TRAINERS,
    )

    assert ORIGIN != LATENT_ORIGIN and RELEASE != LATENT_RELEASE
    assert TRAINERS["research"] != TRAINERS["controls"]
    for anchor in ANCHORS:
        for label, spec in catalog(anchor).items():
            latent = spec.get("refinement") == "diffusion"
            expected = (LATENT_ORIGIN, LATENT_RELEASE) if latent else (ORIGIN, RELEASE)
            assert screen_origin(label, spec) == expected
            with pytest.raises(ValueError, match="target placement"):
                screen_origin(label, dict(spec, refinement="none" if latent else "diffusion"))
