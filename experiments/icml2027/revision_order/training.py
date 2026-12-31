"""Contrast page order on three authenticated training packets."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from bridge_probe import training as frozen
from confirmation_training.binding import bind
from data import check
from one_index.training import BASELINE
from . import lookup, VERSION


def entry(task, support, native, eligible, later, earlier):
    required = set(support[-1:] if task == "update" else support)
    check(
        set(native) == set(later) == set(earlier)
        and len(set(native)) == 2
        and eligible == (later != earlier)
        and (not eligible or (later[0] > later[1] and earlier == later[::-1])),
        "different members or chronology",
    )
    out = Counter(
        queries=1, eligible=int(eligible), all_required=int(required <= set(native))
    )
    hit = native[0] in required
    out["native_first"] = int(hit)
    for name, pair in (("later", later), ("earlier", earlier)):
        good = pair[0] in required
        out.update(
            {
                name + "_first": int(good),
                name + "_changes": int(pair != native),
                name + "_gain": int(good and not hit),
                name + "_loss": int(hit and not good),
            }
        )
        if task == "update":
            out[name + "_stale_first"] = int(pair[0] == support[0])
    if task == "update":
        out["both_versions"] = int(set(support) == set(native))
        out["native_stale_first"] = int(native[0] == support[0])
    return out


def score(rows, tokens, tags=None):
    result = frozen._empty()
    chosen = [i for i, row in enumerate(rows) if row["task"] != "plain"]
    check(len(chosen) == frozen._LINKED, "different training rows")
    for start in range(0, len(chosen), 8):
        batch = chosen[start : start + 8]
        positions = {tuple(a for a, _ in rows[i]["answers"]) for i in batch}
        check(len(positions) == 1, "different cut positions")
        cuts = next(iter(positions))
        pages = torch.from_numpy(tokens[batch].astype("int32")).reshape(
            len(batch), -1, 16
        )
        paths = lookup(pages, torch.tensor(cuts) // 16)
        outputs = [p.tolist() for p in paths]
        for b, i in enumerate(batch):
            row = rows[i]
            task = row["task"]
            # Only the scorer sees support locations and roles.
            for j, (a, labels) in enumerate(frozen._labels(row, tags)):
                check(cuts[j] == a, "wrong training query")
                metrics = entry(task, labels, *(p[b][j] for p in outputs))
                result["all_queries"][task].update(metrics)
                if not j:
                    result["first_query"][task].update(metrics)
    check(not tags, "incomplete annotations")
    return result


def verify(a, b):
    for scope, stats in b.items():
        for task, row in stats.items():
            v = a[scope][task]
            n = v["queries"]
            check(
                n == row["queries"]
                and v["native_first"] == row["lexical_any_required_first"]
                and v["all_required"] == row["lexical_all_required_top2"]
                and v["later_changes"] + v["earlier_changes"] == v["eligible"] <= n,
                "native counts disagree",
            )
            for k in ("later", "earlier"):
                check(
                    v[k + "_first"]
                    == v["native_first"] + v[k + "_gain"] - v[k + "_loss"]
                    and v[k + "_gain"] + v[k + "_loss"] <= v[k + "_changes"],
                    "unmatched order changes",
                )
            if task == "update":
                check(
                    v["both_versions"] == row["lexical_all_evidence_top2"]
                    and v["native_stale_first"] == row["lexical_stale_first"],
                    "different update support",
                )


def evaluate(path):
    baseline = Path(frozen.__file__).parent / "evidence" / "training-coverage.json"
    expected = json.loads(frozen._verified(baseline, BASELINE))
    result = bind(frozen.replay, _score=score)(path)
    verify(result["pooled"], expected["pooled"])
    for name, r in result["training_only"].items():
        verify(r, expected["training_only"][name])
    return dict(version=VERSION, baseline=BASELINE, **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(cli.parse_args().training_root),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
