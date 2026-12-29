"""Fabricated records test the numerical, scope, clock and receipt gates only."""

from copy import deepcopy

import pytest
from long_training import contract as c
from projection_profile.tests.test_evidence import ADDRESSES, GIB, PINS_HERE, example as old
from route_profile import evidence as e
from route_profile.probe import CONTROLS, EXPECTED

PINS = dict(PINS_HERE, study=e.VERSION, routing=c.digest("route"), treatments=list(e.MODES))


def example(mode, index=0, allocation="one"):
    row = old("cast" if mode == "native" else "padded", index, allocation)
    row.update(mode=mode, version=e.VERSION, software=deepcopy(PINS))
    row["permit"].update(version=e.VERSION, mode=mode)
    row["probe"] = [
        dict(
            rank=k,
            rows=480,
            entries=480 * 8192,
            sha256=EXPECTED[k],
            controls=dict(CONTROLS),
            peak=GIB,
            reserved=2 * GIB,
            board=3 * GIB,
        )
        for k in range(8)
    ]
    for rank in row["edges"]:
        for r in rank:
            r[4] = e.ROUTES[mode].copy()
    return row


def review(*rows):
    return e.review(rows, PINS, ADDRESSES, [c.digest(v["permit"]) for v in rows])


def test_paired_then_reversed():
    a, b = example("native"), example("saved", 1)
    d, f = example("saved", 2, "two"), example("native", 3, "two")
    single = review(a, b)
    assert single["time_criterion_repeated"] is None and not single["approved"]
    result = review(a, b, d, f)
    assert result["time_criterion_repeated"] and result["synthetic"]
    assert not result["training_dispatch"] and not result["hardware_qualified"]
    for row in result["trials"]:
        assert row["fractional_speedup"] == pytest.approx(1 / 9)
        assert "original" not in row and "reuse" not in row
        for mode in e.MODES:
            info = row[mode]
            assert info["scratch_bytes_written"] == 2 * 12348
            assert info["physical_updates"] == 124 and info["measured_updates"] == 100
            assert info["max_allocated_gib"] == 70 and info["probe_peak_bytes"] == GIB
            active = int(mode == "saved")
            assert info["measured_route_work"] == dict(
                builds=3200 * active,
                forward=12800,
                replay=12800,
                cumulative_plan_bytes=52428800 * active,
                plan_backward=3200 * active,
            )
    with pytest.raises(ValueError, match="reversed"):
        review(a, b, example("native", 2, "two"), example("saved", 3, "two"))


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(version=e.old.VERSION),
        lambda r: r.update(mode="cast"),
        lambda r: r.update(approved=True),
        lambda r: r.update(preflight_ns=1),
        lambda r: r.update(preflight_ns=101 * e.NANO),
        lambda r: r["permit"].update(mode="native"),
        lambda r: r["permit"].update(release="f" * 64),
        lambda r: r["software"].update(routing=c.digest("other")),
        lambda r: r["state"]["final"].update(gradients=c.digest("wrong")),
        lambda r: r["baseline"]["state"]["two"].update(moments=c.digest("other")),
        lambda r: r["baseline"]["rows"][2].update(state_loss=-0.0),
        lambda r: r["baseline"].update(snapshot=r["snapshot"]),
        lambda r: r["baseline"]["edges"][0][0].__setitem__(-1, []),
        lambda r: r["rows"][68].update(grad=1.5),
        lambda r: r["rows"][100].update(seconds=3),
        lambda r: r["rows"][99].update(peak_board_fraction=0.999),
        lambda r: r["row_casts"].__setitem__(0, 480),
        lambda r: r["edges"][0][50].__setitem__(0, 3),
        lambda r: r["edges"][0][8].__setitem__(2, 120),
        lambda r: r["edges"][3][4].__setitem__(-1, e.ROUTES["native"]),
        lambda r: r["edges"][0][55][-1].__setitem__(1, 15),
        lambda r: r["edges"][1][7][-1].__setitem__(2, 12),
        lambda r: r["edges"][2][0][-1].__setitem__(3, 64000),
        lambda r: r["edges"][3][2][-1].__setitem__(4, 4.0),
        lambda r: r["probe"][0].update(entries=480 * 1024),
        lambda r: r["probe"][2].update(rank=3),
        lambda r: r["probe"][3].update(sha256=c.digest("other")),
        lambda r: r["probe"][1].update(sha256=r["probe"][0]["sha256"]),
        lambda r: r["probe"][4].update(board=79 * GIB),
        lambda r: r["probe"][5].update(peak=0),
        lambda r: r["probe"][6]["controls"].update(mixed=c.digest("bad")),
        lambda r: r["devices"][1].update(device="MIG H100"),
        lambda r: r["cuda_uuid_sha256"].__setitem__(0, c.digest("different")),
    ],
)
def test_reject_one_changed_field(change):
    b = example("saved", 1)
    change(b)
    with pytest.raises(ValueError):
        review(example("native"), b)


def test_matching_cross_arm_error_rejected():
    a, b = example("native"), example("saved", 1)
    for receipt in (a, b):
        receipt["probe"][7]["sha256"] = c.digest("wrong on both")
    with pytest.raises(ValueError, match="shortlist"):
        review(a, b)


def test_external_approval():
    a, b = example("native"), example("saved", 1)
    with pytest.raises(ValueError, match="permit"):
        e.review([a, b], PINS, ADDRESSES, [c.digest(a["permit"]), c.digest("other")])
    b["permit"]["output"] = a["permit"]["output"]
    with pytest.raises(ValueError, match="scratch"):
        review(a, b)
