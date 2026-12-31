"""Training-only, label-blind routing comparison. No LM weights or scheduler calls."""

from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from architecture import lexical
from architecture.archive import Pages
from bridge_probe import training as frozen
from .lookup import History, rerank


BASELINE = "ecb0fbd530fe14199b00e518e7866460befc0817f15f11254c8be00a4eb396de"


@torch.no_grad()
def decide(x, pos):
    """Evaluate sparse cuts with the same ordered-event lookup used for full segments."""
    frozen._check(
        x.ndim == 3
        and x.dtype == torch.int32
        and x.size(2) == 16
        and 0 < x.size(1) <= lexical.MAX_PAGES
        and ((x >= 0) & (x < 248070)).all()
        and pos.ndim == 1
        and pos.dtype == torch.long
        and len(pos) > 0
        and bool(((pos > 0) & (pos % 2 == 0) & (pos <= x.size(1))).all())
    )
    table = History(x, 0, None)
    ids = Pages((x,))
    q = x.index_select(1, pos - 1)
    raw = table.read(lexical._buckets(q), pos, 2)
    standard = lexical._rerank(q, raw, ids, pos)[..., :2]
    diag = {}
    two = rerank(table, ids, q, pos, diag)[..., :2]
    return standard, diag["first_pass"], two


def totals():
    return {
        s: {t: Counter() for t in frozen._TASKS} for s in ("first_query", "all_queries")
    }


def measure(rows, tokens, tags=None, *, size=8):
    outcome = totals()
    work = [i for i, r in enumerate(rows) if r["task"] != "plain"]
    frozen._check(len(work) == frozen._LINKED and type(size) is int and size > 0)
    for start in range(0, len(work), size):
        indices = work[start : start + size]
        coords = {tuple(a for a, _ in rows[i]["answers"]) for i in indices}
        frozen._check(len(coords) == 1)
        cuts = next(iter(coords))
        pos = torch.tensor(cuts, dtype=torch.long) // 16
        pages = torch.from_numpy(tokens[indices].astype("int32")).view(
            len(indices), -1, 16
        )
        answers = torch.stack(decide(pages, pos), dim=2).tolist()
        for i, records in zip(indices, answers, strict=True):
            row = rows[i]
            task = row["task"]
            # This is the first access to evidence labels for this batch.
            for j, (a, support) in enumerate(frozen._labels(row, tags)):
                original, first, second = map(tuple, records[j])
                frozen._check(
                    a == cuts[j]
                    and first[0] == second[0]
                    and all(
                        len(set(p)) == 2 and 0 <= min(p) <= max(p) < a // 16 - 1
                        for p in (original, first, second)
                    )
                )
                delta = frozen._record(task, support, original, second)
                reduced = frozen._record(task, support, original, first)
                results = {
                    k.replace("bridge", "conditional"): v for k, v in delta.items()
                }
                results.update(
                    {
                        k.replace("bridge", "direct46"): v
                        for k, v in reduced.items()
                        if k.startswith("bridge_")
                    }
                )
                results["redirected"] = int(first != second)
                results["changed_primary"] = int(original[0] != first[0])
                outcome["all_queries"][task].update(results)
                if not j:
                    outcome["first_query"][task].update(results)
    frozen._check(not tags)
    return outcome


def verify(observed, baseline):
    for scope, stats in baseline.items():
        frozen._check(set(stats) == set(observed[scope]))
        for task, historical in stats.items():
            row = observed[scope][task]
            frozen._check(
                all(
                    row[k] == v
                    for k, v in historical.items()
                    # lexical_only is a discordant count against a different
                    # challenger, not a marginal property of the baseline.
                    if k == "queries"
                    or (k.startswith("lexical_") and k != "lexical_only")
                )
            )
            frozen._check(
                row["lexical_all_required_top2"]
                == row["both_hit"] + row["lexical_only"]
                and row["conditional_all_required_top2"]
                == row["both_hit"] + row["conditional_only"]
            )
            frozen._check(
                row["queries"]
                == sum(
                    row[k]
                    for k in (
                        "both_hit",
                        "both_miss",
                        "lexical_only",
                        "conditional_only",
                    )
                )
            )


def run(root):
    directory = frozen._root(root)
    artifact = (
        Path(__file__).resolve().parents[1]
        / "bridge_probe"
        / "evidence"
        / "training-coverage.json"
    )
    previous = json.loads(frozen._verified(artifact, BASELINE))
    manifests = [
        frozen._manifest(directory, name, pin) for name, _, pin in frozen._RELEASES
    ]
    labels = frozen._verified(
        directory.parent / "hl-next16/raw/links.jsonl", frozen._LINKS
    )
    tags = {r["slot"]: r for r in map(json.loads, labels.splitlines())}
    frozen._check(len(tags) == len(labels.splitlines()) == frozen._LINKED)
    pooled = totals()
    packets = {}
    for (name, cohort, _), release in zip(frozen._RELEASES, manifests, strict=True):
        folder = directory / name
        rows = json.loads(frozen._verified(folder / "rows.json", release["rows"]))
        frozen._check(
            len(rows) == frozen._ROWS
            and Counter(r["task"] for r in rows) == release["tasks"]
        )
        tokens = frozen._tokens(folder / "tokens.u32", release["tokens"])
        measured = measure(rows, tokens, tags if cohort == "screen" else None)
        del tokens
        verify(measured, previous["training_only"][cohort])
        for scope, stats in measured.items():
            for task, record in stats.items():
                pooled[scope][task].update(record)
        packets[cohort] = measured
        print(cohort, "checked", file=sys.stderr, flush=True)
    verify(pooled, previous["pooled"])
    return dict(training_only=packets, pooled=pooled, baseline=BASELINE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--training-root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(parser.parse_args().training_root),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
