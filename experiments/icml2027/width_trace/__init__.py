"""Reconcile reviewed cycle-four allocation summaries against public boundary receipts."""

from hashlib import sha256
import json
import math
from pathlib import Path

import boundary_snapshot as boundary
from boundary_snapshot import report as chain
from efficiency_v4.cost import ROLES, check
import width_checks as wc
from width_work import diagnose, trace
from width_work.__main__ import report as rebuild_counts
from width_work.evidence import load

HERE = Path(__file__).resolve().parent
COUNTS = "74bed1b51330220a50c49e0c718fdebd5f40ff0372b5e041f15261cf8cf44e85"
AUDIT = "ebe1db7f798fd7eaf6a2e313e75c809f81d4aba81772a3840616a75fd2225e5e"
NAMES = {f"{arm}-{n}.json": (n, arm) for n in wc.STOPS[1:] for arm in ROLES}
EPS = 1e-5


def fields(x, names):
    check(type(x) is dict and x.keys() == set(names), "unexpected receipt fields")


def integers(record, *keys):
    check(all(type(record[k]) is int for k in keys), "expected integer counts")


def equal(x, y):
    check(wc._number(x) and math.isclose(x, y, rel_tol=1e-12), "inconsistent trace arithmetic")


def _inputs():
    """The lead publishes raw-byte digests separately from unmodified attest outputs."""
    pins = wc._read(HERE, "pins")
    fields(pins, ("answers", "artifacts"))
    answers, files = pins["answers"], pins["artifacts"]
    folder = HERE / "evidence"
    check(
        type(files) is dict
        and files.keys() <= NAMES.keys()
        and not folder.is_symlink()
        and files.keys() == {p.name for p in folder.glob("*.json")},
        "unmatched evidence paths",
    )
    fields(answers, {str(boundary.STOPS[NAMES[name][0]][1].start + 1) for name in files})
    items = {}
    for name, key in NAMES.items():
        if name not in files:
            continue
        raw = wc._file(folder, name).read_bytes()
        check(sha256(raw).hexdigest() == files[name], "changed attestation")
        items[key] = wc._parse(raw)
    return answers, items


def _rank_checks(r, restart):
    integers(r, "rank_updates", "exact_rank_updates", "values_per_rank_update")
    count = 16 if restart else 8
    exact = r["exact_rank_updates"]
    scalars = r["max_abs_scalar"]
    fields(scalars, wc.LOSSES)
    sample = r["max_abs_sample"]
    ratio = r["max_fraction_of_logged_scalar_tolerance"]
    check(
        0 <= exact <= count
        and r["rank_updates"] == count
        and r["values_per_rank_update"] == 11523
        and all(wc._number(v) and v >= 0 for v in (*scalars.values(), sample, ratio)),
        "invalid rank diagnostics",
    )
    high = max(scalars.values())
    # An unsigned difference d can satisfy the worker test only when
    # d <= max(1e-5, 0.002*(abs(logged)+d)). Summaries cannot recover signs.
    check(
        (exact == count) == (max(high, sample) == 0)
        and (ratio == 0) == (high == 0)
        and ratio <= min(high / EPS, 1 / (1 - 0.002)) + 1e-12
        and max(scalars["router"], scalars["state_loss"]) <= EPS
        and r["scalar_bound_sufficient"] is (ratio <= 1.0)
        and r["sample_absolute_bound_sufficient"] is (sample <= EPS)
        and r["drift_alarm"] is (max(high, sample) > EPS),
        "inconsistent replay bounds",
    )


def _clock(d, initial, current):
    c = d["clock"]
    fields(
        c,
        (
            "credited_update_h100h",
            "trainer_h100h",
            "other_trainer_h100h",
            "events",
            "receipt",
            "instrumented_h100h",
        ),
    )
    integers(c, "events")
    start, stop = d["start"], d["stop"]
    # Charge the final exit and each checkpoint event once. The opening
    # allocation also records two restores and one instrumented repetition.
    saves = sum(
        i % 128 == 0 or i == stop or (initial and i <= start + 2)
        for i in range(start + 1, stop + 1)
    )
    events = stop - start + saves + 1 + 3 * initial
    check(
        boundary.pin(c["receipt"])
        and c["events"] == events
        and wc._number(c["trainer_h100h"])
        and 0 < c["trainer_h100h"] <= 2880 / 7.5,
        "wrong allocation clock",
    )
    equal(c["credited_update_h100h"], current["interval"]["optimizer_gpu_hours"])
    equal(c["other_trainer_h100h"], c["trainer_h100h"] - c["credited_update_h100h"])
    equal(c["instrumented_h100h"], d["trace"]["instrumented_seconds"] / 450 if initial else 0)
    check(0 <= c["instrumented_h100h"] <= c["other_trainer_h100h"], "uncovered trace charge")


def _allocation(d, arm, stop, records, template):
    fields(
        d,
        "arm start stop kind status width positions cumulative_positions allocation restart profile trace clock drift_alarm receipt".split(),
    )
    for key in ("allocation", "restart", "trace", "profile"):
        fields(
            d[key],
            (
                template[key]
                if key != "allocation"
                else ("updates", "training_throughput", "peak_board_fraction", "peak_board_gib")
            ),
        )
    integers(d, "start", "stop", "width", "positions", "cumulative_positions")
    integers(d["allocation"], "updates")
    integers(d["restart"], "discarded_positions")
    integers(
        d["trace"],
        "sample_step",
        "matrix_flops",
        "workers",
        "positions",
        "mass_coordinates",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    index, stage = boundary.STOPS[stop]
    first, width = stage.start, stage.width
    opening = first + 119
    initial = stop == opening
    start = first - 1 if initial else opening
    check((arm, stop) in records and (arm, opening) in records, "missing public boundary")
    current, profile = records[arm, stop], records[arm, opening]
    x = current["interval"]
    status = "held at development gate" if current["reported_gate"] is False else "complete"
    check(
        boundary.pin(d["receipt"])
        and (d["arm"], d["start"], d["stop"], d["width"]) == (arm, start, stop, width)
        and current["previous"] == start
        and d["kind"] == ("profile" if initial else "stage_end")
        and d["status"] == status
        and d["positions"] == x["positions"] == (stop - start) * 16 * width
        and d["cumulative_positions"] == current["positions"] == boundary.positions(stop),
        "wrong allocation identity or gate",
    )
    a, p = d["allocation"], d["profile"]
    check(
        a["updates"] == x["updates"] == stop - start
        and a["peak_board_fraction"] == x["peak_fraction"]
        and a["peak_board_gib"] == x["peak_board_gib"],
        "allocation dimensions",
    )
    equal(a["training_throughput"], x["positions_per_second"])
    raw = json.dumps(p, sort_keys=True, allow_nan=False, indent=2).encode()
    check(
        sha256(raw).hexdigest() == profile["sidecars"]["profile"] == current["sidecars"]["profile"]
        and profile["sidecars"]["replay"] == current["sidecars"]["replay"]
        and (p["stage"], p["width"], p["first"], p["last"], p["warmup"], p["measured"])
        == (index, width, first + 20, opening, 20, 100)
        and p["training_throughput"] > 0
        and p["peak_board_fraction"] < 0.968
        and p["peak_board_fraction"] <= profile["interval"]["peak_fraction"]
        and p["peak_board_gib"] <= profile["interval"]["peak_board_gib"],
        "profile differs from pinned sidecar",
    )
    restart, t = d["restart"], d["trace"]
    _rank_checks(restart, True)
    _rank_checks(t, False)
    check(
        d["drift_alarm"] is (restart["drift_alarm"] or t["drift_alarm"])
        and restart["discarded_positions"] == 32 * width
        and boundary.pin(restart["receipt"])
        and t["workers"] == 8
        and t["sample_step"] == first + 1
        and t["positions"] == 16 * width
        and t["mass_coordinates"] == 8 * 2 * (width // 32 - 2) * 256
        and boundary.pin(t["execution_sha256"])
        and 0 < t["peak_allocated_bytes"] <= t["peak_reserved_bytes"] <= 80 * 2**30
        and wc._number(t["instrumented_seconds"])
        and t["instrumented_seconds"] > 0,
        "inconsistent opening replay",
    )
    equal(t["matrix_flops_per_position"], t["matrix_flops"] / t["positions"])
    equal(
        t["estimated_per_gpu_matrix_tflops"],
        t["matrix_flops_per_position"] * p["training_throughput"] / 8e12,
    )
    check(
        wc._number(t["unmasked_matrix_flops_per_position"])
        and t["unmasked_matrix_flops_per_position"] >= t["matrix_flops_per_position"],
        "negative causal savings",
    )
    _clock(d, initial, current)
    if initial:
        # The measured region ends before the exit, and its durations omit warmup.
        measured = 100 * width * 16 / p["training_throughput"] / 450
        check(
            measured <= p["trainer_hours"] <= d["clock"]["trainer_h100h"]
            and measured <= d["clock"]["credited_update_h100h"],
            "unexpected measured clock",
        )


def _work(arm, width, t, answer_count, old):
    measured = t["matrix_flops"]
    match = diagnose(arm, width, measured)
    check(
        type(answer_count) is int
        and match["step"] == t["sample_step"]
        and match["implied_answers"] == answer_count,
        "different signed answer count",
    )
    check(
        sum(trace(arm, width, answer_count, outer=match["scenario"]).values()) == measured,
        "inconsistent work reconstruction",
    )
    expected = sum(trace(arm, width, answer_count).values())
    return dict(
        scenario=match["scenario"],
        answers=answer_count,
        observed=measured / old["matrix_flops"],
        expected=expected / old["matrix_flops"],
        per_position=t["matrix_flops_per_position"] / old["matrix_flops_per_position"],
    )


def report():
    """Only summarize received allocations. Verify the earlier schedule independently."""
    answers, items = _inputs()
    root = Path(wc.__file__).resolve().parents[1]
    check(boundary.file_hash(Path(wc.__file__)) == AUDIT, "changed allocation checker")
    counts = boundary.read(root / "width_work/counts.json", COUNTS)
    check(wc._same(counts, rebuild_counts()), "work forecast mismatch")
    prior = load("width_checks/profile-8954.json")["readers"]
    records = chain.report()
    seen, work = {}, {}
    seals = set()
    for (stop, arm), d in items.items():
        _allocation(d, arm, stop, records, prior[arm])
        check(d["receipt"] not in seals, "duplicate allocation commitment")
        seals.add(d["receipt"])
        t = d["trace"]
        key = t["sample_step"], arm
        check(wc._same(t, seen.setdefault(key, t)), "changed opening trace at stage end")
        if key not in work:
            work[key] = _work(arm, d["width"], t, answers[str(key[0])], prior[arm]["trace"])
    return items, work
