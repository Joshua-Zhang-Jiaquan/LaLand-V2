from itertools import permutations

import pytest

from retention_review import forecast as f


@pytest.fixture(scope="module")
def setup():
    pins = sorted({128, 512, *(s for w in f.stages.CAPS for s in f.Stage(w).pins)})
    return dict(
        rows={i: dict(loop=i < 10, confirmation_bytes=i, transfer_bytes=100 - i) for i in f.ROSTER},
        grid=f.monitor.retention(None, [])[1:],
        pins=pins,
        writes=sorted(set(pins) | set(range(128, max(pins) + 1, 128))),
        complete=f.AFTER_21,
        finalists=4,
    )


def test_plan_contract(setup):
    assert len(setup["pins"]) == 22 and len(setup["writes"]) == 112
    assert set(setup["pins"]).issubset(setup["writes"])
    assert len(setup["grid"]) == 12 and len(setup["complete"]) + 6 == 21
    assert max(setup["pins"]) == 11778
    assert not set(setup["grid"]).intersection({128, 512})


@pytest.mark.parametrize("finalists", [2, 4])
@pytest.mark.parametrize("rolling", [True, False])
def test_envelope_against_all_ordered_choices(setup, finalists, rolling):
    # Independent enumeration forces each winning pair to be among the finalists.
    obj = f.estimate(**{**setup, "finalists": finalists}, rolling=rolling)
    n = finalists // 2
    sc, fc, pc = (4, 13, 26) if rolling else (2, 12, 22)
    screens = sc * sum(f.ROSTER.difference(f.AFTER_21))
    values = []
    for left in permutations(range(7, 10), n):
        for right in permutations(range(10, 39), n):
            pair = left[0] + right[0]
            values.append(screens + fc * (sum(left) + sum(right)) + pc * (3 * pair + (200 - pair)))
    assert obj["remaining_screen_bytes"] == screens
    assert obj["byte_ranges"]["all_phases"] == dict(minimum=min(values), maximum=max(values))
    assert obj["byte_ranges"]["phase_d_scheduled_writes"]["minimum"] == 112 * (200 + 2 * 17)


def test_all_complete(setup):
    result = f.estimate(**{**setup, "complete": tuple(f.ROSTER)})
    assert result["remaining_screen_bytes"] == 0 and not result["pending_screens"]
    assert result["byte_ranges"]["all_phases"]["minimum"] > 0


@pytest.mark.parametrize(
    "key,bad",
    [
        ("pins", [128, 512]),
        ("grid", [640, 768]),
        ("writes", [1]),
        ("finalists", True),
        ("finalists", 3),
        ("complete", [7, 7]),
        ("complete", [39]),
        ("complete", [True]),
        ("rolling", 0),
    ],
)
def test_invalid(setup, key, bad):
    with pytest.raises(ValueError):
        f.estimate(**{**setup, key: bad})


@pytest.mark.parametrize(
    "change", [{"loop": 1}, {"transfer_bytes": -1}, {"confirmation_bytes": 1.5}]
)
def test_invalid_sizes_or_group(setup, change):
    rows = {**setup["rows"], 7: {**setup["rows"][7], **change}}
    with pytest.raises(ValueError):
        f.estimate(**{**setup, "rows": rows})


def test_missing_role_and_incomplete_roster(setup):
    rows = {k: {**v, "loop": False} for k, v in setup["rows"].items()}
    with pytest.raises(ValueError):
        f.estimate(**{**setup, "rows": rows})
    with pytest.raises(ValueError):
        f.estimate(**{**setup, "rows": {}})


def test_actual_meta_catalog():
    data = f.forecast()
    assert data["ready_to_train"] is False
    assert sum(row["loop"] for row in data["tensor_bytes"]) == 9
    assert len(data["tensor_bytes"]) == 32
    assert data["scenarios"]["4-fixed"]["byte_ranges"]["all_phases"]["minimum"] > 975 * 2**30
    assert len(data["scenarios"]["2-fixed"]["pending_screens"]) == 17
