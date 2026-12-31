"""Paired wall-time analysis for the registered 65K crossover. No accelerator imports."""

from math import isfinite, isclose
from statistics import fmean
import numpy as np

from donor_65.members import require

MODES = ("native", "cast", "retain", "both")
ORDER = MODES + MODES[::-1]
TIMED = 100
POSITIONS = 1048576
DRAWS = 10000
CARDS = 8


def summarize(durations):
    """Two orders, four modes in canonical order, 100 updates per cell.

    Positive saving means shorter synchronized duration. Shared resample indices
    preserve the workload and the two counterbalanced repetitions.
    """
    d = np.asarray(durations, dtype=np.float64)
    require(
        d.shape == (2, 4, TIMED) and np.isfinite(d).all() and (d > 0).all(),
        "need two complete, positive crossover measurements",
    )
    times = d.sum(-1)
    # For each bootstrap replicate, draw the same ten contiguous ten-step
    # blocks for all arms and both orders. Units are seconds over 100 updates.
    counts = np.random.default_rng(42).multinomial(10, [0.1] * 10, size=DRAWS)
    boot = np.einsum("db,omb->dom", counts, d.reshape(2, 4, 10, 10).sum(-1))

    def interval(samples):
        return list(map(float, np.quantile(samples, [0.025, 0.975])))

    def savings(point, draws):
        means = point / 100
        samples = draws.mean(-1) / 100
        limits = interval(samples)
        return dict(
            seconds_per_update=float(means.mean()),
            order_means=means.tolist(),
            order_ci95=[interval(v / 100) for v in draws.T],
            ci95=limits,
            consistent_positive=bool(min(means) > 0 and limits[0] > 0),
        )

    modes = {}
    for i, mode in enumerate(MODES):
        total = float(times[:, i].sum())
        ratio = boot[:, :, 0].sum(1) / boot[:, :, i].sum(1)
        modes[mode] = dict(
            total_positions=2 * TIMED * POSITIONS,
            total_seconds=total,
            positions_per_second=2 * TIMED * POSITIONS / total,
            order_positions_per_second=(TIMED * POSITIONS / times[:, i]).tolist(),
            ratio=float(times[:, 0].sum() / total),
            ratio_ci95=interval(ratio),
            saved=savings(times[:, 0] - times[:, i], boot[:, :, 0] - boot[:, :, i]),
        )

    def extra(t):
        return (t[..., 1] + t[..., 2]) - (t[..., 0] + t[..., 3])

    return dict(
        measured_updates_per_mode=200,
        blocks=10,
        draws=DRAWS,
        seed=42,
        modes=modes,
        more_than_additive=savings(extra(times), extra(boot)),
    )


def time_check(timestamps, elapsed):
    """Original timer starts after the barrier and ends after the CUDA synchronization."""
    x = np.asarray(timestamps, dtype=np.float64)
    require(
        x.shape == (CARDS, 2)
        and np.isfinite(x).all()
        and (x > 0).all()
        and (x[:, 1] > x[:, 0]).all()
        and x[:, 0].max() < x[:, 1].min()
        and isfinite(elapsed)
        and elapsed > 0
        and isclose(
            elapsed, float((x[:, 1] - x[:, 0]).max()), rel_tol=1e-11, abs_tol=1e-8
        ),
        "elapsed time is not the maximum full-update rank duration",
    )
    return x


def telemetry(intervals, boards, samples):
    """Use only independent readings inside each card's own measured intervals.

    Supply [(time.monotonic(), hashed_board_id, busy_fraction, watts, used_gib), ...]
    in chronological order per card. Warmups and inter-update gaps are excluded.
    """
    spans = np.asarray(intervals, dtype=np.float64)
    require(
        spans.shape == (TIMED, CARDS, 2)
        and np.isfinite(spans).all()
        and (spans[:, :, 1] > spans[:, :, 0]).all()
        and (spans[1:, :, 0] >= spans[:-1, :, 1]).all()
        and len(boards) == len(set(boards)) == CARDS,
        "overlapping intervals or repeated devices",
    )
    ranks = {k: i for i, k in enumerate(boards)}
    selected = []
    cells = np.zeros((TIMED, CARDS, 3), dtype=np.float64)
    visits = np.zeros((TIMED, CARDS), dtype=np.int64)
    prev = [-np.inf] * CARDS
    for at, device, busy, watts, gib in samples:
        require(
            device in ranks
            and all(isfinite(q) for q in (at, busy, watts, gib))
            and 0 <= busy <= 1
            and watts > 0
            and 0 < gib <= 81,
            "malformed periodic sample",
        )
        i = ranks[device]
        require(at > prev[i], "stale or unordered monitor")
        prev[i] = at
        step = int(np.searchsorted(spans[:, i, 1], at, side="right"))
        if step < TIMED and spans[step, i, 0] <= at < spans[step, i, 1]:
            visits[step, i] += 1
            selected.append((busy, watts, gib))
            cells[step, i] += (busy, watts, gib)
    require(visits.min() > 0, "missing periodic coverage of a timed rank update")
    names = ("busy_fraction", "power_watts", "used_gib")
    means = cells / visits[:, :, None]
    duration = spans[:, :, 1] - spans[:, :, 0]
    weighted = (means * duration[:, :, None]).sum(0) / duration.sum(0)[:, None]
    return dict(
        samples=len(selected),
        samples_per_card=visits.sum(0).tolist(),
        min_per_card_update=int(visits.min()),
        max_per_card_update=int(visits.max()),
        equal_cards_and_updates=dict(
            zip(names, means.mean((0, 1)).tolist(), strict=True)
        ),
        duration_weighted_equal_cards=dict(
            zip(names, weighted.mean(0).tolist(), strict=True)
        ),
        **{
            k: fmean(v) for k, v in zip(names, zip(*selected, strict=True), strict=True)
        },
    )
