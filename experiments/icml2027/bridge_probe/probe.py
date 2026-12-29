"""Run serial, synthetic-only paired controls and fixed-cost lookup measurements."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .control import lexical
from .fixtures import cases
from .index import PrefixIndex

METHODS = ("lexical62", "direct30", "direct60", "bridge62")


def run_case(case):
    # The search methods receive only raw IDs. No case type, seed, page
    # positions, task labels or target tokens are passed to either stage.
    x = case.prefix
    direct = lexical(x)
    index = PrefixIndex().extend(x)
    source = index.select(bridge=False)
    chained = index.select()
    wide = PrefixIndex(depth=4).extend(x).select(bridge=False)
    assert source.selected == chained.direct
    assert 30 <= chained.posting_ids <= 62 and chained.frequency_reads <= 30
    assert chained.raw_candidate_pages <= chained.posting_ids and wide.posting_ids == 60
    methods = (direct, source.selected, wide.selected, chained.selected)
    needed = set(case.required)
    stats = Counter()
    for name, pair in zip(METHODS, methods, strict=True):
        assert len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < len(x) // 16 - 1
        stats[name] = int(needed <= set(pair))
        stats[name + "_anchor"] = int(case.required[0] in pair)
        stats[name + "_reply_first"] = int(case.required[-1] == pair[0])
    stats.update(
        dict(
            rows=1,
            direct_nominations_all=int(needed <= set(chained.direct_candidates)),
            combined_nominations_all=int(needed <= set(chained.proposed)),
            bridge_ordered=int(tuple(case.required) == chained.selected),
            bridge_changed_pair=int(chained.expanded),
            bridge_changed_set=int(set(chained.selected) != set(chained.direct)),
            proposal_ids=chained.posting_ids,
            staged=chained.raw_candidate_pages,
            frequencies=chained.frequency_reads,
        )
    )
    return stats


def contrast(records, control, target="bridge62"):
    delta = np.array([r[target] - r[control] for r in records])
    wins = int((delta > 0).sum())
    losses = int((delta < 0).sum())
    n = len(delta)
    # Sampling the three possible within-stream differences is equivalent
    # to independently resampling whole paired streams with replacement.
    draws = np.random.default_rng(42).multinomial(
        n, [wins / n, losses / n, (n - wins - losses) / n], size=10000
    )
    q = np.quantile((draws[:, 0] - draws[:, 1]) / n, (0.025, 0.975))
    return dict(wins=wins, losses=losses, estimate=float(delta.mean()), ci95=q.tolist())


def experiment(seeds=128):
    all_rows = defaultdict(list)
    for i in range(seeds):
        for case in cases(40400 + i):
            all_rows[case.name].append(run_case(case))
        low = next(cases(40400 + i, vocabulary=128))
        all_rows["small_vocab"].append(run_case(low))
    summary = {}
    for name, rows in all_rows.items():
        totals = Counter()
        for row in rows:
            totals.update(row)
        summary[name] = dict(
            counts=totals, bridge_minus={k: contrast(rows, k) for k in METHODS[:-1]}
        )
    paired = {}
    for left, right in (("related", "changed"), ("related", "moved"), ("near", "near_changed")):
        paired[left + "_and_" + right] = {
            k: sum(a[k] * b[k] for a, b in zip(all_rows[left], all_rows[right], strict=True))
            for k in METHODS
        }
    return dict(seed_start=40400, streams=seeds, positions=16384, conditions=summary, paired=paired)


def scaling(replicates=16, repeats=16):
    profile = []
    # Warm the NumPy dispatch path using a disjoint stream.
    PrefixIndex().extend(next(cases(42011)).prefix).select()
    for length in (16384, 65536, 131072, 262144, 524288):
        builds = []
        times = []
        totals = Counter()
        for j in range(replicates):
            data = next(cases(70100 + j, length))
            start = time.process_time_ns()
            idx = PrefixIndex().extend(data.prefix)
            builds.append((time.process_time_ns() - start) / 1e6)
            for k in range(repeats):
                start = time.process_time_ns()
                response = idx.select()
                times.append((time.process_time_ns() - start) / 1e3)
                if k == 0:
                    reference = response
                else:
                    assert response == reference
            totals.update(
                dict(
                    direct_all=int(set(data.required) <= set(response.direct)),
                    bridge_all=int(set(data.required) <= set(response.selected)),
                    posting_ids=response.posting_ids,
                    raw_pages=response.raw_candidate_pages,
                    frequency_reads=response.frequency_reads,
                )
            )
        profile.append(
            dict(
                positions=length,
                streams=replicates,
                per_stream_queries=repeats,
                build_ms_median=round(float(np.median(builds)), 3),
                query_us_median=round(float(np.median(times)), 3),
                query_us_p95=round(float(np.quantile(times, 0.95)), 3),
                storage=idx.storage,
                totals=totals,
            )
        )
    return dict(seed_start=70100, profile=profile)


def high_water_kib():
    """Read Linux image peak, excluding a launcher high-water mark inherited on exec."""
    path = Path("/proc/self/status")
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("use an unused aggregate path")
    report = dict(
        platform="CPU NumPy synthetic",
        numpy=np.__version__,
        paired=experiment(),
        timing=scaling(),
        peak_process_kib=high_water_kib(),
    )
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    for name, data in report["paired"]["conditions"].items():
        print(name, [data["counts"].get(k, 0) for k in METHODS])
    print("paired", report["paired"]["paired"])
    for timing in report["timing"]["profile"]:
        print(timing["positions"], timing["query_us_median"], timing["totals"])


if __name__ == "__main__":
    main()
