"""Reconcile ordinary training exposure, paired placements and inventory bounds."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/exposure.tex"
HISTORY = "history_ceiling/summary.json"
PAIRED = "paired_tails/summary.json"
SHARDS = "training_shards/aggregate.json"
SOURCES = {
    HISTORY: "bfb6c7a4a5b06858847cb9949887e0fc374202c9c11edfc38e9ce4e7ff6d1e43",
    PAIRED: "4816ba02ea47baae1cf962eb8ee382dd7cddcfb937264b26e5bf1f7b69791f5b",
    SHARDS: "34e7ac968839bca0115ed105fb8b7926dc32c936d8ed44fda706eaad407e7567",
}
DESIGNS = {
    "history_ceiling/DESIGN.md": "2f30d62bfc421a1f58cfa20ab92770096750bf668f476ca916da7a2d81bdc8d3",
    "paired_tails/DESIGN.md": "0842a69894d5e6adaa3bbde3782a68f2a8da275e7dd65a4bd84bae56521d56d1",
    "training_shards/DESIGN.md": "5a2e80f333e88890bde0968a63bc3108790bf1872c0ab60e5763aa6faf794311",
}
FIRST, LAST = 11651, 11778
WIDTH, TILE = 524288, 4096
PRIOR, GUARD = WIDTH // 2 + 1, 65 * TILE
DOMAINS = {"en", "zh", "math", "qa"}


def need(ok):
    if not ok:
        raise ValueError("inconsistent training exposure evidence")


def load():
    data = {}
    for name, pin in (SOURCES | DESIGNS).items():
        raw = (INPUTS / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        if name in SOURCES:
            data[name] = json.loads(raw)
    return data


def totals(rows):
    need(set(rows) == DOMAINS)
    for row in rows.values():
        need(row.keys() == rows["en"].keys())
        need(all(type(x) is int and x >= 0 for x in row.values()))
    return {k: sum(row[k] for row in rows.values()) for k in rows["en"]}


def check_pairs(row, slots, native, tails):
    placed, swap, end = row["placed"], row["crossed"], row["measured"]
    need(row["ordinary_positions"] == slots * WIDTH and native == row["native_strict"])
    need(row["tails"] == tails["eligible_records"])
    need(placed == min(2 * row["host_pairs"], row["with_partner"]))
    need(placed <= row["with_partner"] <= row["long_enough"] <= row["tails"])
    need(row["with_partner"] % 2 == 0 and 2 * row["host_pairs"] <= slots)
    # Each length-matched pair contributes two equal prefixes and two equal endings.
    need(swap % (2 * TILE) == end % (2 * TILE) == 0)
    need(placed * TILE <= swap <= end <= swap + placed * TILE)
    need(row["replaced"] == swap + GUARD * placed + end <= placed * WIDTH)
    gain = row["replaced"] - PRIOR * placed
    need(0 <= gain <= tails["units"] and row["intact_strict"] == native + gain)
    need(row["exchanged_strict"] == native + end + (GUARD - PRIOR) * placed)


def reconcile(data):
    h, p, s = data[HISTORY], data[PAIRED], data[SHARDS]
    need(h["method"]["DESIGN.md"] == DESIGNS["history_ceiling/DESIGN.md"])
    need(p["protocol"]["paired_tails/DESIGN.md"] == DESIGNS["paired_tails/DESIGN.md"])
    need(s["protocol"] == DESIGNS["training_shards/DESIGN.md"])
    need(s["history"] == p["protocol"][HISTORY] == SOURCES[HISTORY])
    need(s["inventory"] == h["inputs"]["inventory"]["supply.json"])
    need(h["width"] == WIDTH and set(h["quotas"]) == DOMAINS)
    need(sum(h["quotas"].values()) == (LAST - FIRST + 1) * 12)
    budget = WIDTH * sum(h["quotas"].values())
    strict = h["thresholds"][str(PRIOR)]
    once = {}
    for k in ("assigned", "unused_suffix", "all_groups", "selected", "other"):
        item = strict["maxima"][k]["once"]["1"]
        need(totals(item["by_domain"]) == item["total"])
        once[k] = item["by_domain"]
    need(once["all_groups"] == s["verified_baseline"])
    need(0 < s["training_source_shards"] <= s["training_groups"] == h["groups"])
    added = totals(s["additional"])
    need(added["groups"] == s["additional_groups"])
    need(p["coverage"] == "ordinary training metadata" and p["min_target_distance"] == GUARD + 1)
    total = totals(p["by_domain"])
    need(total == p["total"] and total["ordinary_positions"] == h["ordinary_targets"] == budget)
    need(strict["scheduled"]["targets"] == total["native_strict"])
    need(0 < p["affected_updates"] <= min(LAST - FIRST + 1, total["placed"] // 2))
    need(total["placed"] <= 12 * p["affected_updates"])
    ceiling, expanded = {}, {}
    for d, slots in h["quotas"].items():
        group, extra = once["all_groups"][d], s["additional"][d]
        for field in group:
            need(group[field] == once["selected"][d][field] + once["other"][d][field])
        count = extra["eligible_lengths"]
        need(count <= extra["rows"] and count <= extra["units"] <= count * (WIDTH - PRIOR))
        # Every contributing record fits in its own ordinary slot in these bounds.
        need(group["segments"] == group["eligible_records"] <= slots - count)
        ceiling[d] = group["units"]
        expanded[d] = group["units"] + extra["units"]
        check_pairs(
            p["by_domain"][d], slots, once["assigned"][d]["units"], once["unused_suffix"][d]
        )
    native = totals(once["assigned"])
    need(
        h["thresholds"]["262144"]["scheduled"]["targets"]
        == total["native_strict"] + native["eligible_records"]
    )
    views = {
        label: {d: row[key + "_strict"] for d, row in p["by_domain"].items()}
        for label, key in (("Scheduled", "native"), ("Intact", "intact"), ("Swapped", "exchanged"))
    }
    views[f"{h['groups']} groups"] = ceiling
    views[f"{h['groups'] + added['groups']} groups"] = expanded
    return total, added, native["eligible_records"], views


def render(data):
    need(data.keys() == SOURCES.keys())
    for name, pin in SOURCES.items():
        raw = (json.dumps(data[name], sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        need(sha256(raw).hexdigest() == pin)
    t, added, records, views = reconcile(data)
    p, s = data[PAIRED], data[SHARDS]
    math = p["by_domain"]["math"]
    budget = t["ordinary_positions"]
    need(records == 2)
    rows = []
    for label, counts in views.items():
        n = sum(counts.values())
        rows.append(rf"{label} & {n:,} & {counts['math']:,} & {100*n/budget:.5f} \\")
    table = "\n".join(rows)
    return rf"""\subsection{{Distant context within one record}}
\label{{app:source-exposure}}
At steps {FIRST:,}--{LAST:,}, each reader's schedule assigns
12 ordinary rows of {WIDTH:,} positions per update, or
{budget:,} targets in total. A target qualifies if more
than 262,144 immediately preceding positions belong to the
same record in the same row. A contiguous run of length \(n\)
contributes \(\max(0,n-262{{,}}145)\) targets.
Only two records contribute under the original schedule.

\begin{{table}}[!ht]
\caption{{Qualifying targets per reader. Math is a subset of
the total. Share uses all ordinary targets at this width.
The last two rows give upper bounds. All five
scenarios draw on overlapping records.}}
\label{{tab:source-exposure}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\toprule
Scenario & Total & Math & Share (\%) \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Paired proposal.}}
We kept the training schedule unchanged. Using metadata
alone (Table~\ref{{tab:source-exposure}}), we formed
{t['placed']//2} pairs from {t['tails']} unused record endings that could
contribute, matching source tags and crop lengths.
They would replace {t['replaced']:,} positions across {p['affected_updates']} updates,
preserving all {t['native_strict']:,} original qualifying targets.
Intact keeps each crop together. Swapped exchanges the
openings within pairs, preserving the token multiset at
each position in each update. The two proposals
share {t['measured']:,} comparison targets at least
{p['min_target_distance']:,} positions beyond the last swapped token.
Math supplies {100*math['measured']/t['measured']:.2f}\% of these targets.
Histories overlap, and swapping can affect local losses
at the joins. To isolate distant effects, compare identical
targets at fixed weights.

\paragraph{{Supply bounds.}}
We allowed one window per record up to a record length of
1,048,576 and kept the domain quotas.
The original {s['training_groups']} index groups span {s['training_source_shards']} source and shard
pairs. Another {added['groups']} groups on those same pairs add at most
{added['units']:,} qualifying targets from {added['eligible_lengths']} records.
These length bounds can include duplicates and excluded text.
They cover only the represented shards. Record continuity
alone cannot establish that distant context improves prediction.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(render(load()))
    verify()
