"""Audit the training-only coverage and freeze the conditional replay decision."""

import argparse
import json
from pathlib import Path

from adaptive_postings import VERSION as EARLY
from bridge_probe.training import _TASKS
from data import check, sha, read
from one_index.training import BASELINE

# SHA-256 of original aggregate files including JSON indentation and newline.
ORIGINAL = "fcb29908c5190993da3149ded646c703324122651465c430c8e0ac9dc5327dd5"
FIRST = "282ca62a6d234a48e44aca8f4bd70091dba82c5f488764975d3b741b28ce5877"
SIZES = dict(math=9808, related=12256, span=19744, update=7344)
STAT = "conditional_all_required_top2"
NATIVE = "lexical_all_required_top2"
DIRECT = "direct46_all_required_top2"


def admission(original, proposed):
    check(set(original) == set(proposed) == set(SIZES), "missing task")
    result = {}
    for task, n in SIZES.items():
        a, b = original[task], proposed[task]
        check(
            a["queries"] == b["queries"] == n
            and a[NATIVE] == b[NATIVE]
            and a[DIRECT] == b[DIRECT]
            and all(
                type(r[k]) is int and 0 <= r[k] <= n
                for r in (a, b)
                for k in (NATIVE, DIRECT, STAT)
            ),
            "unmatched posting policies",
        )
        if task == "related":
            result[task] = b[STAT] >= a[STAT]
        else:
            result[task] = 1000 * (b[NATIVE] - b[STAT]) <= n
    return result


def compact(parts):
    out = {}
    for scope in ("first_query", "all_queries"):
        columns = {}
        for task in _TASKS:
            a, b, c = (p[scope][task] for p in parts)
            check(
                a[NATIVE] == b[NATIVE] == c[NATIVE]
                and a[DIRECT] == c[DIRECT]
                and a[STAT] == c["one_index_implied_hits"]
                and a[STAT] + c["restoration_gain"] - c["restoration_loss"] == c[STAT]
                and c["failed_gain"] + c["redirected_gain"] == c["conditional_only"]
                and c["failed_loss"] + c["redirected_loss"] == c["lexical_only"]
                and a["queries"] == b["queries"] == c["queries"],
                "different native control",
            )

            def cell(r, adaptive):
                info = dict(
                    provisional=r[DIRECT],
                    hits=r[STAT],
                    wins=r["conditional_only"],
                    losses=r["lexical_only"],
                    changed_set=r["changed_set"],
                    reordered_only=r["reordered_only"],
                )
                check(
                    a[NATIVE] + info["wins"] - info["losses"] == info["hits"],
                    "unmatched gains",
                )
                if adaptive:
                    info.update(
                        {
                            k: r[k]
                            for k in (
                                "bypassed",
                                "attempted",
                                "failed",
                                "redirected",
                                "restored",
                                "failed_changed",
                                "redirected_changed",
                            )
                        }
                    )
                    check(
                        info["bypassed"] + info["attempted"] == r["queries"]
                        and info["failed"] + info["redirected"] == info["attempted"]
                        and info["failed_changed"] + info["redirected_changed"]
                        == info["changed_set"] + info["reordered_only"],
                        "unmatched movements",
                    )
                return info

            columns[task] = dict(
                queries=a["queries"],
                native=a[NATIVE],
                conditional=cell(a, False),
                bigrams_deferred=cell(b, True),
                unigrams_deferred=dict(
                    **cell(c, True),
                    **{
                        key: c[key]
                        for key in (
                            "restoration_gain",
                            "restoration_loss",
                            "failed_gain",
                            "failed_loss",
                            "redirected_gain",
                            "redirected_loss",
                        )
                    },
                ),
            )
        out[scope] = columns
    return out


def verify(paths, expected):
    from adaptive_postings.unigram import VERSION
    from evaluation.long_context import is_hash

    check(len(paths) == 3 and is_hash(expected), "three training-only receipts")
    pins = [ORIGINAL, FIRST, expected]
    check(
        all(
            p.is_file() and not p.is_symlink() and sha(p) == h
            for p, h in zip(paths, pins, strict=True)
        ),
        "training-only digest",
    )
    parts = [read(p) for p in paths]
    check(
        all(p["baseline"] == BASELINE for p in parts)
        and parts[1]["policy"] == EARLY
        and parts[2]["policy"] == VERSION,
        "different training implementation",
    )
    controls = compact([p["pooled"] for p in parts])
    tests = admission(
        parts[0]["pooled"]["all_queries"], parts[2]["pooled"]["all_queries"]
    )
    cohorts = {
        name: compact([p["training_only"][name] for p in parts])
        for name in ("screen", "early", "late")
    }
    for scope, tasks in controls.items():
        for task, r in tasks.items():
            for k, v in r.items():
                items = [c[scope][task][k] for c in cohorts.values()]
                check(
                    (
                        all(sum(z[j] for z in items) == q for j, q in v.items())
                        if isinstance(v, dict)
                        else sum(items) == v
                    ),
                    "pooling mismatch",
                )
    return dict(
        split="training",
        positions=3 * 4096 * 16384,
        receipts=pins,
        policy=[EARLY, VERSION],
        criteria=tests,
        admit=all(tests.values()),
        pooled=controls,
        cohorts=cohorts,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reports", nargs=3, type=Path, required=True)
    cli.add_argument("--expected", required=True)
    args = cli.parse_args()
    print(
        json.dumps(
            verify(args.reports, args.expected),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
