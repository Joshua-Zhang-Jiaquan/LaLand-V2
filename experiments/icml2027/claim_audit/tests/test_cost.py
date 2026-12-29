"""Raw measurement, storage and answer-accounting forgeries."""

from copy import deepcopy

import pytest
from evaluation import serving
from evaluation.long_context import digest
from claim_audit import cost
from .synthetic import build, meter


@pytest.fixture(scope="module")
def fixture():
    args, parts = build()
    grid = cost.index(args["intent"], args["lock"], parts["packet"])
    return args, parts, grid


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("committed_tokens", 5),
        ("state_device_bytes", -1),
        ("archive_device_bytes", 10**9),
        ("index_capacity", 0),
        ("index_occupied", 1025),
        ("index_device_bytes", 3),
        ("cache_misses", 1),
        ("candidate_misses", 513),
        ("selected_pages", 1025),
        ("copy_candidates", 1),
        ("inserted_pages", 1),
        ("h2d_bytes", False),
        ("bad", 1),
        ("d2h_bytes", 1.5),
    ],
)
def test_impossible_or_unrecognized_meter(key, value):
    bad = meter(16384)
    bad[key] = value
    with pytest.raises(ValueError):
        cost._meter(bad, 16384, True)


def test_architecture_meter_groups():
    full = meter(16384)
    cost._meter(full, 16384, True)
    for keys in (cost.BASE, cost.BASE | cost.READS):
        partial = {k: full[k] for k in keys}
        cost._meter(partial, 16384, False)
        if keys == cost.BASE:
            with pytest.raises(ValueError):
                cost._meter(partial, 16384, True)
    remote = dict(
        full,
        cache_misses=10,
        staged_pages=10,
        h2d_bytes=600,
        copy_candidates=32,
        copy_id_host_bytes=0,
        copy_id_device_bytes=128,
    )
    cost._meter(remote, 16384, True)
    for bad in (
        None,
        {},
        dict(remote, h2d_bytes=0),
        {k: v for k, v in full.items() if k != "index_device_bytes"},
    ):
        with pytest.raises(ValueError):
            cost._meter(bad, 16384, True)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ttft", True),
        ("prompt_seconds", 0),
        ("request_seconds", float("inf")),
        ("request_seconds", 1.125),
        ("board_watts", None),
        ("board_joules", 5.0),
        ("generation_seconds", 2.0),
        ("board_watts", 550.0),
        ("full_prefill_seconds", float("nan")),
    ],
)
def test_impossible_samples(fixture, key, value):
    grid = fixture[2]
    c, spec = next(iter(next(iter(grid.values())).values()))
    bad = c["samples"][0].copy()
    bad[key] = value
    with pytest.raises(ValueError):
        cost._sample(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("peak_allocated_bytes", 10**9),
        ("peak_reserved_bytes", 0),
        ("process_peak_rss_bytes", False),
        ("output_sha256", None),
        ("repeats", True),
        ("workload", "7" * 64),
        ("request_tokens", 16384),
        ("output_tokens", True),
        ("hardware", {}),
        ("batch", 1.0),
        ("meter", {}),
        ("warmups", True),
    ],
)
def test_bad_cell(fixture, key, value):
    args, parts, grid = fixture
    cp = next(iter(grid))
    c, spec = next(iter(grid[cp].values()))
    bad = {**c, key: value}
    with pytest.raises(ValueError):
        cost._cell(bad, cp, spec, args["intent"], True)


@pytest.mark.parametrize("bad", [True, -1, 1.0, 2, None])
def test_forged_denominator_even_with_consistent_summary(fixture, bad):
    args, parts, grid = fixture
    cp = next(iter(grid))
    c, spec = next(iter(grid[cp].values()))
    c = dict(c, summary=serving.summary(c["samples"], 1, 256, bad, True))
    with pytest.raises(ValueError):
        cost._cell(c, cp, spec, args["intent"], True)


@pytest.mark.parametrize(
    "case", ["correct", "label", "prediction", "eos", "token", "missing", "width", "extraneous"]
)
def test_paired_private_scoring(fixture, case):
    args, parts, grid = fixture
    grid = deepcopy(grid)
    outputs = deepcopy(parts["predictions"]["serving"])
    targets = deepcopy(parts["targets"]["serving"])
    cp = next(iter(grid))
    w = next(iter(grid[cp]))
    c, spec = grid[cp][w]
    if case == "correct":
        c["summary"] = serving.summary(c["samples"], 1, 256, 0, True)
        cost._cell(c, cp, spec, args["intent"], True)
    elif case == "label":
        targets[w][0][0] += 1
    elif case == "prediction":
        outputs[cp][w][0][-1] += 1
    elif case == "eos":
        outputs[cp][w][0].pop()
    elif case == "token":
        outputs[cp][w][0][-1] = 248070
        c["output_sha256"] = digest(outputs[cp][w])
    elif case == "missing":
        del outputs[cp][w]
    elif case == "width":
        targets[w][0].pop()
    elif case == "extraneous":
        targets[digest("private key")] = []
    with pytest.raises(ValueError):
        cost.grade(grid, outputs, targets)


def test_independent_efficient_receipt(fixture):
    args, parts, _ = fixture
    lock = deepcopy(args["lock"])
    lock["serving"]["efficient"] = digest("different efficient control")
    p = parts["packet"]
    grid = deepcopy(p["timings"])
    old = p["comparisons"]["positions"][0]["control"]["training"]
    model = dict(
        old,
        variant=lock["serving"]["efficient"],
        checkpoint=digest("third"),
        run_id="third",
        cost_trace=digest("third trace"),
    )
    grid["45"]["efficient_training"] = model
    for c in grid["45"]["control"]:
        c["checkpoint"] = model["checkpoint"]
    packet = dict(p, timings=grid)
    assert model["checkpoint"] in cost.index(args["intent"], lock, packet)
    for key, value in (
        ("checkpoint", old["checkpoint"]),
        ("source", digest("changed")),
        ("run_id", old["run_id"]),
        ("positions", 1),
        ("world", 8.0),
    ):
        grid["45"]["efficient_training"] = {**model, key: value}
        with pytest.raises(ValueError):
            cost.index(args["intent"], lock, packet)


def test_serialized_duration_with_parallel_cells(fixture):
    args, parts, grid = fixture
    # Five repeats of 32+64 seconds in the longest cell. Distinct calls may overlap.
    receipt = dict(args["receipt"], completed_at="2026-01-04T00:08:00Z")
    cost.check_clock(grid, receipt)
    with pytest.raises(ValueError):
        cost.check_clock(grid, dict(receipt, completed_at="2026-01-04T00:07:59Z"))
