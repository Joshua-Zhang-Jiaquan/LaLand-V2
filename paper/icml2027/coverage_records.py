"""Authenticate the trained query comparison and rebuild the appendix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import window_records

HERE = Path(__file__).resolve().parent
TEX = HERE / "results/coverage.tex"
SOURCES = {
    "coverage-37.json": "850ae869dfd37c674270875cbcc3d1c7acf4692bb3b70c0e277a03d274f08c9c",
    "coverage-38.json": "3611b89da280580e66b825208aedbc98bca9562de20ac4ac68eb951f835ac4c5",
    "route-control-37.json": "c433e98847380d378f3f9306e49b424c41dafa02c76935444a179e7271205356",
    "route-control-38.json": "b5d63431d0a823139603b64db357ed444dec6b91bcf5558e39701138d172db44",
}
SLOTS = {37: "sparse", 38: "hybrid"}
COLUMNS = ("1-2", "3-16", "17-64", "65+")
FIELDS = {
    "candidates": "candidate_hit",
    "shortlist": "shortlist_hit",
    "selected": "hit",
    "regions": "region_hit",
}


def need(test):
    if not test:
        raise ValueError("inconsistent query coverage evidence")


def load():
    inputs = dict(SOURCES)
    for i, family in SLOTS.items():
        name = f"s{i}-{family}-s42.json"
        inputs[name] = window_records.SOURCES[name]
    result = {}
    for name, pin in inputs.items():
        raw = (window_records.SCREENS / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        result[name] = json.loads(raw)
    return result


def pooled(z, a, b):
    if type(z) is dict:
        need(z.keys() == a.keys() == b.keys())
        for k in z:
            pooled(z[k], a[k], b[k])
    else:
        need(all(type(x) is int and x >= 0 for x in (z, a, b)) and z == a + b)


def check_counts(row, n):
    need(row["queries"] == n)
    for kind in (
        "first_to_next",
        "first_to_next_common_pool",
        "native_to_full_top2",
        "next_common_to_all",
        "next_to_edited",
    ):
        for p in row[kind].values():
            need(p["both"] + p["neither"] + p["gains"] + p["losses"] == n)
            need(p["before"] == p["both"] + p["losses"] and p["after"] == p["both"] + p["gains"])
    rounds = row["first_to_next"]
    for which, col in (("first", "before"), ("next", "after")):
        grid = row["native_outcome_by_full_rank"][which]
        need(
            set(grid)
            == {"posting_cap", "projection_miss", "selected", "top_two_cut", "shortlist_cut"}
        )
        need(all(set(v) == set(COLUMNS) for v in grid.values()))
        totals = [sum(v[k] for v in grid.values()) for k in COLUMNS]
        need(sum(totals) == n)
        for j, k in enumerate(("full_top2", "full_top16", "full_top64"), 1):
            need(sum(totals[:j]) == rounds[k][col])
        overlap = row["native_to_full_top2"][which]
        need(overlap["after"] == totals[0] and overlap["both"] == grid["selected"]["1-2"])
        selected = sum(grid["selected"].values())
        need(selected == overlap["before"] == rounds["selected"][col])
        shortlist = selected + sum(grid["top_two_cut"].values())
        need(shortlist == rounds["shortlist"][col])
        need(shortlist + sum(grid["shortlist_cut"].values()) == rounds["candidates"][col])
    for key, stats in rounds.items():
        need(stats["after"] == row["next_to_edited"][key]["before"])
    # The common pool keeps the first set of eligible pages. The final query
    # has the same full top-two membership on this pool as on the later pool.
    bridge = row["next_common_to_all"]["full_top2"]
    fixed = row["first_to_next_common_pool"]["full_top2"]
    need(bridge["gains"] == bridge["losses"] == 0 and fixed == rounds["full_top2"])
    need(rounds["full_top2"]["before"] == rounds["selected"]["before"] == 0)


def validate(data, i, family):
    filename = f"s{i}-{family}-s42.json"
    screen = data[filename]
    dev = screen["intervals"][-1]["development"]
    stage = data[f"coverage-{i}.json"]
    name = f"route-control-{i}.json"
    replay = data[name]
    need(stage["query_replay_sha256"] == stage["verified_prior_sha256"] == SOURCES[name])
    need(stage["version"] == "query-coverage-dev-v1" and replay["version"] == "query-timing-dev-v1")
    for record in (stage, replay):
        need(record["slot"] == i and record["family"] == family)
        need(record["report"] == window_records.SOURCES[filename] and record["step"] == 512)
        need(record["checkpoint"] == screen["checkpoint"] and record["panel"] == dev["panel"])
        need(record["source"] == screen["source"] and record["split"] == "development")
        need(
            record["device"] == "cpu"
            and record["precision"] == "float32"
            and record["span"] == 16384
        )
        need(record["published_domain_counts_match"] is True)
        need(set(record["domains"]) == {"english", "chinese"})
        pooled(record["overall"], record["domains"]["english"], record["domains"]["chinese"])
    for lang in ("english", "chinese"):
        g = stage["domains"][lang]
        r = replay["domains"][lang]
        check_counts(g, 20)
        need(
            r["queries"] == 20
            and r["placeholder_pairs_verified"] == 40
            and r["first_changed_by_edit"] == 0
        )
        for key, field in FIELDS.items():
            old = r["routes"][key]
            ref = g["first_reference"][key]
            need(
                ref["cpu_minus_gpu_first"] == 0
                and ref["first"] == ref["published_gpu_first"] == dev["domains"][lang][field]
            )
            need(all(old[k] == v for k, v in ref.items()))
            if key != "regions":
                check = g["first_to_next"][key]
                need(check["before"] == old["first"] and check["after"] == old["next"])
                need(all(check[k] == old[k] for k in ("both", "neither", "gains", "losses")))
    total = stage["overall"]
    check_counts(total, 40)
    need(total["next_to_edited"]["full_top2"]["after"] == 1)
    need(replay["overall"]["routes"]["selected"]["next_changed_by_edit"] == 36)
    return total


def render(data):
    rows = []
    for slot, family in SLOTS.items():
        r = validate(data, slot, family)
        overlap = r["native_to_full_top2"]["next"]
        counts = r["native_outcome_by_full_rank"]["next"]
        no_match, cap = [counts[k]["1-2"] for k in ("projection_miss", "posting_cap")]
        need(no_match + cap == overlap["gains"] == 23 and no_match > cap)
        rows.append(
            family.title()
            + " & "
            + " & ".join(
                map(
                    str,
                    (
                        overlap["before"],
                        overlap["after"],
                        overlap["both"],
                        no_match,
                        cap,
                        overlap["losses"],
                    ),
                )
            )
            + r" \\"
        )
    return (
        r"""\paragraph{Timing and index coverage with trained weights.}
We replayed both trained embedding tables from Table~\ref{tab:window}
on 20 English and 20 Chinese single-key development prompts.
For the first answer position, even ranking all 1,019 legal pages
by the same cosine similarity placed the evidence in the top two
on zero prompts for either model. Repeating the search with the next
query sharply increased coverage (Table~\ref{tab:coverage}).
Restricting this later search to the original pool preserved
every exhaustive top-two hit and miss. Substituting an unrelated
key left one such hit in each model. The edit changed the ordered
indexed pair in 36 of 40 later lookups and in none of the first lookups.

\begin{table}[!ht]
\caption{Evidence page counts on the later lookup, with 1,021 legal
pages. Indexed and Full count top-two hits under the bounded and
exhaustive rankings. Shared counts hits common to both. Missed
bucket and Cap partition full-only hits according to whether any
projection table matched and whether its posting list retained the page.
Extra counts indexed-only hits.}
\label{tab:coverage}
\centering
\footnotesize
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Control & Indexed & Full & Shared & Missed bucket & Cap & Extra \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}

Each index missed 23 pages that exhaustive scoring ranked in the
top two. Most missed all four angular buckets. Reranking a fixed
candidate list cannot restore an absent page. These FP32 CPU replays
matched the original GPU first-read counts by language. They measure
page coverage on the same exploratory probes. They neither recompute
answers nor establish performance at other lengths.
"""
    )


def verify():
    need(render(load()) == TEX.read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
