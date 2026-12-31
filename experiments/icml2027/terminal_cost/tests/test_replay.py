"""Generated clocks and archived aggregate anchors. No new scores or private logs."""

import copy
import json

import pytest

import boundary_snapshot as b
from terminal_effect import GRIDS
from terminal_cost import clocks, run
from wide_language import run as ordinary


def entry(n):
    stage, part = next(
        (i, s) for i, s in enumerate(b.cost.STAGES) if s.start <= n <= s.end
    )
    width, batch = (15936, 16) if n == 8834 else (part.width, part.batch)
    return dict(
        stage=stage,
        step=n,
        width=width,
        batch=batch,
        tokens=b.positions(n),
        seconds=16.0,
        throughput=width * batch / 16.0,
        hours=1.5,
        objective=4.0,
        grad=0.25,
    )


@pytest.mark.parametrize(
    "n", [1, 8834, 8835, 10883, 11394, 11395, 11520, 11650, 11651, 11778]
)
def test_updates(n):
    row = entry(n)
    encode = lambda d: (json.dumps(d) + "\n").encode()
    assert clocks.update(n, encode(row), 1.0) == row
    for key, val in (
        ("step", n + 1),
        ("width", 16),
        ("tokens", 10),
        ("stage", True),
        ("batch", 4),
        ("seconds", 0),
        ("hours", 0.5),
        ("throughput", 15),
        ("objective", "nan"),
        ("grad", False),
    ):
        with pytest.raises(ValueError):
            clocks.update(n, encode(dict(row, **{key: val})), 1.0)
    with pytest.raises(ValueError):
        clocks.update(n, encode(row).strip(), 1.0)


def test_scheduled_points():
    assert b.file_hash(run.HERE / "DESIGN.md") == run.DESIGN
    assert set(GRIDS) == {11394, 11650, 11778}
    for endpoint, grid in GRIDS.items():
        width = b.STOPS[endpoint][1]
        assert width.end == endpoint and grid[0] == width.start - 1
        assert grid[1] == width.start + 119
        assert grid[-1] == endpoint
        assert grid[2:-1] == tuple(n for n in ordinary.SAVES if grid[1] < n < endpoint)
        assert all(ordinary.ANCHORS[n] in grid for n in grid[1:])
    assert b.positions(11778) == 10**10


def test_incomplete_or_wrong_grid(tmp_path):
    for grid in ((10882,), (11002, 10882), (10882, 10882), (10882, False)):
        with pytest.raises(ValueError):
            run.load_points(tmp_path, grid, {})
    for target in (11002, 11770, True):
        with pytest.raises(ValueError):
            run.run(tmp_path, target)


def test_private_grid_needs_distinct_arms(monkeypatch, tmp_path):
    grid = GRIDS[11778]
    # A complete set of summaries for some other stage may not satisfy this stage.
    fake = {"all-11394.json": "a" * 64}
    monkeypatch.setattr(run, "_parse", lambda data: copy.deepcopy(fake))
    with pytest.raises(ValueError, match="incomplete four-reader"):
        run.load_points(tmp_path, grid, {})
    with pytest.raises(ValueError):
        clocks.clock(tmp_path, "F1", {}, {11778: None})
