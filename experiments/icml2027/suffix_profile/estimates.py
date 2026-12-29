"""Reconstruct token parity and synchronized paired runtime on private numerical records."""

import numpy as np
from data import check

from . import protocol as p
from .capture import TRACE, SHAPE

MEMORY = ("allocated_before", "allocated_peak", "reserved_peak", "board_before", "board_after")


def valid_rows(rows):
    check(
        type(rows) is list
        and len(rows) == p.BATCH
        and all(
            set(r) == set(p.FIELDS) and all(type(r[k]) in (float, int) for k in p.FIELDS)
            for r in rows
        ),
        "invalid metric rows",
    )
    x = np.asarray([[r[k] for k in p.FIELDS] for r in rows], dtype=np.float64)
    check(
        np.isfinite(x).all()
        and np.all(x[:, :5] >= 0)
        and np.all(x[:, 2:4] <= 1)
        and x[0, 5] == x[1, 5],
        "invalid suffix means",
    )
    return x


def validate_trace(record, trace):
    check(
        trace.shape == SHAPE
        and trace.dtype == TRACE
        and len(record["accuracy"]) == 2
        and all(
            len(rep) == p.BATCHES and all(len(x) == len(p.METHODS) for x in rep)
            for rep in record["accuracy"]
        ),
        "invalid accuracy shape",
    )
    rows = np.array(
        [[[valid_rows(point) for point in batch] for batch in rep] for rep in record["accuracy"]]
    )
    ce = trace["ce"].astype(np.float64)
    masked = trace["masked"].astype(np.float64)
    ok = trace["correct"]
    changed = trace["changed"]
    first = ok[:, :, :1]
    check(
        np.isfinite(ce).all()
        and np.isfinite(masked).all()
        and ce.min() >= 0
        and masked.min() >= 0
        and ok.max() <= 1
        and changed.max() <= 1
        and not changed[:, :, 0].any()
        and np.all((first == ok) | (changed == 1))
        and not ((first == 1) & (ok == 1) & (changed == 1)).any()
        and np.array_equal(ce[:, :, 0, ..., ::32], masked[:, :, 0, ..., ::32]),
        "invalid token witnesses",
    )
    expected = np.stack(
        (ce.mean(-1), ce[..., ::32].mean(-1), ok.mean(-1), ok[..., ::32].mean(-1), masked.mean(-1)),
        axis=-1,
    )
    # Match host float64 reconstruction to each float32 device reduction.
    check(
        np.array_equal(expected[..., 2:4], rows[..., 2:4])
        and np.allclose(expected, rows[..., :5], rtol=2e-6, atol=1e-7),
        "aggregate differs from token witness",
    )
    return rows


def _quantiles(x):
    a = np.asarray(x, dtype=np.float64)
    return dict(
        zip(
            ("min", "p05", "p50", "p95", "p99", "max"),
            np.quantile(a, [0, 0.05, 0.5, 0.95, 0.99, 1]).tolist(),
            strict=True,
        )
    )


def _delta(a, b):
    x = a.astype(np.float64) - b
    d = np.abs(x)
    return dict(
        mean=float(x.mean()),
        mean_absolute=float(d.mean()),
        absolute=_quantiles(d),
        unequal=int((d != 0).sum()),
        over_1e_5=int((d > 1e-5).sum()),
        over_1e_3=int((d > 1e-3).sum()),
        over_1e_2=int((d > 1e-2).sum()),
    )


def _parity(trace, rows):
    # [rank, batch, method, document, token or metric]. All observers share source order.
    baseline = trace[:, :, 0]
    methods = []
    for k, method in enumerate(p.METHODS):
        x = trace[:, :, k]
        scores = rows[:, :, k]
        record = dict(
            method=method,
            documents=int(x.size / p.SUFFIX),
            tokens=x.size,
            mean=dict(zip(p.FIELDS, scores.mean((0, 1, 2)).tolist(), strict=True)),
        )
        if k:
            corrections = x["correct"].astype(int) - baseline["correct"]
            gaps = scores - rows[:, :, 0]
            record.update(
                ce=_delta(x["ce"], baseline["ce"]),
                first=_delta(x["ce"][..., ::32], baseline["ce"][..., ::32]),
                masked=_delta(x["masked"], baseline["masked"]),
                top1_changes=int(x["changed"].sum()),
                first_top1_changes=int(x["changed"][..., ::32].sum()),
                correct_to_wrong=int((corrections < 0).sum()),
                wrong_to_correct=int((corrections > 0).sum()),
                max_absolute_row_delta=dict(
                    zip(p.FIELDS, np.abs(gaps).max((0, 1, 2)).tolist(), strict=True)
                ),
                per_domain_nll_delta=dict(
                    zip(
                        p.DOMAINS,
                        gaps[..., 0].reshape(p.WORLD, 4, -1).mean((0, 2)).tolist(),
                        strict=True,
                    )
                ),
            )
        methods.append(record)
    return methods


def _clock_records(entries, i, length, rank, total, rows):
    plan = list(p.trials(i, length, rank))
    check(len(entries) == len(plan), "missing timed call")
    out = []
    for point, (rep, batch, method) in zip(entries, plan, strict=True):
        check(
            set(point) == {"order", "elapsed_ns", "scores", *MEMORY}
            and point["order"] == [rep, batch, method]
            and all(type(v) is int for v in point["order"])
            and all(type(point[k]) is int and point[k] > 0 for k in ("elapsed_ns", *MEMORY))
            and point["allocated_before"]
            <= point["allocated_peak"]
            <= point["reserved_peak"]
            <= p.CAP
            and max(point["board_before"], point["board_after"]) <= total,
            "invalid call, order, memory or elapsed time",
        )
        observed = valid_rows(point["scores"])
        delta = np.abs(observed - rows[batch, method]).max(0)
        out.append(
            (
                rep,
                batch // p.STRIPES,
                method,
                point["elapsed_ns"],
                *[point[k] for k in MEMORY],
                *delta,
            )
        )
    return np.asarray(out, dtype=np.float64)


def _timing(calls):
    # [rank, trial, column]. Trial assignments are fixed across ranks by domain.
    check(np.all(calls[:, :, :3] == calls[:1, :, :3]), "timing schedule mismatch")
    primary = calls[:, calls[0, :, 0] >= 0]
    base = primary[:, primary[0, :, 2] == 0, 3].max(0)
    result = []
    for k, method in enumerate(p.METHODS):
        rows = primary[:, primary[0, :, 2] == k]
        check(
            len(base) == 4 * p.REPEATS
            and np.array_equal(rows[0, :, :2], primary[0, primary[0, :, 2] == 0, :2]),
            "unpaired timing data",
        )
        ns = rows[:, :, 3]
        node = ns.max(0)
        paired = base / node
        median = float(np.median(node))
        all_rows = calls[:, calls[0, :, 2] == k]
        maximum = all_rows[:, :, 4 : 4 + len(MEMORY)].max((0, 1)).astype(np.int64)
        drift = all_rows[:, :, 4 + len(MEMORY) :]
        result.append(
            dict(
                method=method,
                timed_node_calls=len(node),
                rank_calls=ns.size,
                slowest_rank_total_seconds=float(all_rows[:, :, 3].max(0).sum() / 1e9),
                node_slowest_rank_ms=_quantiles(node / 1e6),
                rank_ms=_quantiles(ns / 1e6),
                paired_speedup=_quantiles(paired),
                ratio_of_medians=float(np.median(base) / median),
                median_node_suffix_tokens_per_second=p.WORLD * p.BATCH * p.SUFFIX * 1e9 / median,
                peak_bytes_including_warmup=dict(zip(MEMORY, maximum.tolist(), strict=True)),
                repeat_mismatches_including_warmup=int((drift != 0).any(2).sum()),
                max_repeat_drift=dict(zip(p.FIELDS, drift.max((0, 1)).tolist(), strict=True)),
            )
        )
    return result


def summarize(i, parts):
    check(len(parts) == p.WORLD, "missing workers")
    records, traces = zip(*parts, strict=True)
    accuracy = np.stack([validate_trace(record, trace) for record, trace in parts])
    tokens = np.stack(traces)
    lengths = []
    for l, n in enumerate(p.LENGTHS):
        calls = np.stack(
            [
                _clock_records(
                    r["timings"][l], i, l, rank, r["hardware"]["total"], accuracy[rank, l]
                )
                for rank, r in enumerate(records)
            ]
        )
        lengths.append(
            dict(length=n, accuracy=_parity(tokens[:, l], accuracy[:, l]), timing=_timing(calls))
        )
    return dict(arm=p.ARMS[i], parameters=p.PARAMETERS[i], lengths=lengths)
