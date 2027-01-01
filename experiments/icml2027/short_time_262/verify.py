"""Offline standard-library replay of a caller-pinned timing report and public boundary."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from statistics import median

import aligned_span as previous
from boundary_snapshot import pin
from . import CONFIG, HEADER, INPUTS, ORDERS, PREFIX, admission, check, digest, files, read

# The architecture and parameter storage roles are unchanged at this boundary.
LAYOUT = dict(
    source_storage_bytes=802773132, additional_storage_bytes=401567110,
    prepared_bf16_values=200603011, retained_fp32_values=90272,
    parameter_objects=240, buffer_objects=0,
)
CLOCKS = ("cpu", "wall")


def _storage(rows, width, repeat):
    check(type(rows) is list and len(rows) == 3, "incomplete storage audit")
    for offset, r in zip((0, 32, 64), rows, strict=True):
        n, p = width + offset, PREFIX + offset
        expected = dict(
            neural=n, archived_kv_bytes=n * 2 * 2 * 64 * 2, archived_id_bytes=4 * n,
            page_index_bytes=6 * 2**20, continuation_ids=p, posting_ids=p - 4,
            keys=PREFIX - 16 if repeat else p - 4,
        )
        check(
            set(r) == set(expected) | {"container_bytes", "carry_storage_bytes"}
            and all(type(v) is int and v > 0 for v in r.values())
            and all(r[k] == v for k, v in expected.items())
            and r["carry_storage_bytes"] >= 516 * n + 6 * 2**20
            and r["container_bytes"] >= 8 * (p + r["posting_ids"]),
            "wrong retained state geometry",
        )


def _inspect(row, key, repeat, prepared):
    check(
        set(row) == {"result", "trace", "timeline", "commits", "projections", "setup",
                     "forward", "scratch", "storage"},
        "missing audit field",
    )
    width, queries = CONFIG[key]
    w = dict(previous.work("D", prepared), neural_prefix=width, lexical_prefix=PREFIX)
    result = row["result"]
    obs = result["observed"]
    loss = obs["posterior_nll"]
    check(
        pin(obs["signature"]) and type(loss) is float and 0 <= loss < math.inf
        and digest(obs) == digest(dict(
            signature=obs["signature"], posterior_nll=loss, accepted=64,
            active=64 if repeat else 0, prefix=width, lexical=PREFIX,
            prefill_queries=0, decode_queries=2 * queries,
        ))
        and digest(result) == digest(dict(observed=obs, work=w, layout=LAYOUT if prepared else None))
        and digest(row["projections"]) == digest(dict.fromkeys(previous.OPS, 64 if prepared else 2048))
        and digest(row["scratch"]) == digest([w["block_kv_peak_bytes"]] * 2)
        and row["timeline"] == previous.timeline(width, PREFIX)
        and pin(row["trace"]) and type(row["commits"]) is list
        and len(row["commits"]) == len(set(row["commits"])) == 2 and all(map(pin, row["commits"])),
        "wrong observations, history, work or tensor storage",
    )
    _storage(row["storage"], width, repeat)
    forward = row["forward"]
    previous._casts(forward)
    check(forward["other_cast_values"] > 0, "missing activation casts")
    if prepared:
        previous._casts(row["setup"])
        check(
            row["setup"] == dict(weight_cast_values=LAYOUT["prepared_bf16_values"],
                                 table_casts=1, other_cast_values=0)
            and forward["weight_cast_values"] == forward["table_casts"] == 0,
            "incorrect prepared weight conversions",
        )
    else:
        check(row["setup"] is None and forward["table_casts"] == 64
              and forward["weight_cast_values"] > 64 * 248070 * 256,
              "native comparator has unexpected weight conversions")


def validate_audit(audit):
    check(set(audit) == set(INPUTS), "both generated inputs required")
    expected = {}
    for label, group in audit.items():
        check(set(group) == set(CONFIG), "missing length")
        sizes = []
        for key, pair in group.items():
            check(set(pair) == {"native", "prepared"}, "missing numerical comparator")
            for name, row in pair.items():
                _inspect(row, key, label == "repeat", name == "prepared")
            a, b = pair["native"], pair["prepared"]
            check(
                a["result"]["observed"] == b["result"]["observed"]
                and all(a[k] == b[k] for k in ("trace", "commits", "timeline", "storage")),
                "decoder or carry comparison failed",
            )
            sizes.append([r["container_bytes"] for r in b["storage"]])
            if label == "repeat":
                expected[key] = b["result"]
        check(sizes[0] == sizes[1], "changed continuation container sizes")
    return expected


def _phases(points, recorded):
    a, b, c, d, e, f = points
    deltas = [b - a, c - b, d - c, e - d, f - e]
    check(all(0 < v < 10**13 for v in deltas) and digest(recorded) == digest(deltas),
          "inconsistent or invalid clock intervals")
    return dict(setup=b-a, prefill_only=c-b, prefill=c-a, first=d-c, through_first=d-a,
                next63=e-d, decode=e-c, release=f-e, total=f-a)


def _stats(values):
    return dict(values=values, median=median(values), minimum=min(values), maximum=max(values))


def replay(rows, expected):
    """Rebuild every statistic from the raw clock boundaries, excluding both warmups."""
    check(type(rows) is list and len(rows) == len(ORDERS), "partial run")
    times = {clock: {key: [] for key in CONFIG} for clock in CLOCKS}
    last = [0, 0]
    for i, (pair, order) in enumerate(zip(rows, ORDERS, strict=True)):
        check(type(pair) is list and [r["path"] for r in pair] == list(order), "changed order")
        for r in pair:
            k = r["path"]
            check(set(r) == {"path", "result", "stamps", *CLOCKS}
                  and digest(r["result"]) == digest(expected[k]), "changed predictions or work")
            stamps = r["stamps"]
            check(
                type(stamps) is list and len(stamps) == 6
                and all(type(t) is list and len(t) == 2 and all(type(v) is int for v in t)
                        for t in stamps)
                and all(a < b for a, b in zip(last, stamps[0], strict=True)),
                "invalid or overlapping request timestamps",
            )
            last = stamps[-1]
            for clock, values in zip(CLOCKS, zip(*stamps, strict=True), strict=True):
                parts = _phases(values, r[clock])
                if i:
                    times[clock][k].append(parts)
    report = {}
    for clock, pairs in times.items():
        fields = pairs["S"][0].keys()
        centers = {k: {f: median(t[f] for t in col) for f in fields} for k, col in pairs.items()}
        ratio, savings = {}, {}
        for f in fields:
            pairs_ns = [(s[f], l[f]) for s, l in zip(pairs["S"], pairs["L"], strict=True)]
            ratio[f] = _stats([l / s for s, l in pairs_ns])
            savings[f] = _stats([100 * (1 - s / l) for s, l in pairs_ns])
        report[clock] = dict(median_ns=centers, long_over_short=ratio, short_savings_pct=savings)
    return report


def verify(data, checkpoint, boundary, chain):
    pins = admission(checkpoint, boundary, chain)
    check(
        set(data) == set(HEADER) | {"pins", "decisions", "files", "runtime", "audit", "trials", "report"}
        and digest({k: data[k] for k in HEADER}) == digest(HEADER)
        and data["pins"] == pins and data["files"] == files(),
        "wrong admission, implementation or study",
    )
    gates = data["decisions"]
    check(type(gates) is list and len(gates) == len(set(gates)) == 5
          and all(map(pin, gates)) and gates[-1] == chain
          and set(gates).isdisjoint(set(pins.values()) - {chain}), "invalid gate sequence")
    runtime = data["runtime"]
    check(set(runtime) == {"python", "numpy", "torch", "cpu_capability"}
          and all(type(v) is str and v for v in runtime.values()), "invalid environment")
    result = replay(data["trials"], validate_audit(data["audit"]))
    check(digest(result) == digest(data["report"]), "stale paired statistics")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("archive", type=Path)
    for field in ("sha256", "checkpoint", "boundary", "chain"):
        cli.add_argument("--" + field, required=True)
    args = cli.parse_args()
    check(pin(args.sha256), "external report digest required")
    report = verify(read(args.archive, args.sha256), args.checkpoint, args.boundary, args.chain)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
