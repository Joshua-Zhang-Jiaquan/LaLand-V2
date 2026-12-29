"""Deliberately fabricated cases exercise the offline reader only."""

from copy import deepcopy

import pytest
from long_training import contract as c
from stream_update.tests.test_evidence import ADDRESSES, PINS, arm

from projection_profile import evidence as e

PINS_HERE = dict(PINS, release=c.digest("archive"))
GIB = 1 << 30


def example(mode, index=0, allocation="one"):
    v = arm("original" if mode == "cast" else "reuse", allocation, index)
    v.update(version=e.VERSION, software=PINS_HERE, mode=mode, row_casts=[484] * 8)
    v["permit"] = dict(
        version=e.VERSION,
        mode=mode,
        allocation=v["allocation"],
        output=c.digest(index),
        not_before=1,
        deadline=v["deadline"],
        release=PINS_HERE["release"],
        preflight_seconds=100,
    )
    v["preflight_ns"] = 10 * e.NANO
    v["probe"] = [
        {
            k: dict(
                before=GIB,
                peak=2 * GIB,
                reserved=3 * GIB,
                board=4 * GIB,
                gradient=c.digest("gradient"),
            )
            for k in e.MODES
        }
        for _ in range(8)
    ]
    v["edges"] = [[[4, 80, 130, 20000, 80] for _ in range(121)] for _ in range(8)]
    v["baseline"] = dict(
        rows=deepcopy([*v["rows"][:2], v["replayed"]]),
        state=deepcopy({k: s for k, s in v["state"].items() if k != "final"}),
        snapshot=dict(v["snapshot"], sha256=c.digest(["anchor", index])),
        edges=[[[4, 80, 130, 20000, None] for _ in range(3)] for _ in range(8)],
    )
    return v


def review(*rows):
    return e.review(rows, PINS_HERE, ADDRESSES, [c.digest(x["permit"]) for x in rows])


def test_independent_reversed_paths():
    a, b = example("cast"), example("padded", 1)
    c1, d = example("padded", 2, "two"), example("cast", 3, "two")
    assert review(a, b)["time_criterion_repeated"] is None
    result = review(a, b, c1, d)
    assert result["time_criterion_repeated"] and not result["approved"]
    assert not result["training_dispatch"] and not result["hardware_qualified"]
    for trial in result["trials"]:
        assert trial["fractional_speedup"] == pytest.approx(1 / 9)
        assert "original" not in trial and "reuse" not in trial
        for mode in e.MODES:
            assert trial[mode]["scratch_bytes_written"] == 2 * 12348
            assert trial[mode]["preflight_h100_hours"] == pytest.approx(80 / 3600)
            assert trial[mode]["max_allocated_gib"] == 70
    with pytest.raises(ValueError, match="reversed"):
        review(a, b, example("cast", 2, "two"), example("padded", 3, "two"))


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(version=e.old.VERSION),
        lambda v: v.update(mode="reuse"),
        lambda v: v["permit"].update(mode="padded"),
        lambda v: v.update(preflight_ns=1),
        lambda v: v.update(preflight_ns=90 * e.NANO),
        lambda v: v["baseline"]["rows"][0].update(lr=1),
        lambda v: v["baseline"]["rows"][2].update(grad=3),
        lambda v: v["baseline"]["rows"][2].update(state_loss=-0.0),
        lambda v: v["baseline"]["state"]["two"].update(gradients=c.digest("bad")),
        lambda v: v["baseline"].update(snapshot=v["snapshot"]),
        lambda v: v["probe"][0]["cast"].update(gradient=c.digest("other")),
        lambda v: v["probe"][1]["padded"].update(peak=GIB),
        lambda v: v["probe"][1]["cast"].update(board=79 * GIB),
        lambda v: v["edges"][0][14].__setitem__(4, 0),
        lambda v: v["edges"][1][4].__setitem__(0, 3),
        lambda v: v["edges"][1][4].__setitem__(2, 150),
        lambda v: v["baseline"]["edges"][0][0].__setitem__(1, 16),
        lambda v: v["row_casts"].__setitem__(1, 480),
        lambda v: v["state"]["final"].update(moments=c.digest("other")),
        lambda v: v.update(approved=True),
    ],
)
def test_reject_difference(change):
    a, b = example("cast"), example("padded", 1)
    change(a)
    with pytest.raises(ValueError):
        review(a, b)


def test_unapproved_authorization():
    v = example("cast")
    with pytest.raises(ValueError, match="permit"):
        e.permit(v["permit"], c.digest("other"), PINS_HERE["release"])
