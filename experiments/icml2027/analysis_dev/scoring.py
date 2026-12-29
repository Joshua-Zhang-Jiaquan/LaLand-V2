"""Reproduce serial development scores and paired document confidence intervals."""

import argparse
from pathlib import Path
import numpy as np

from data import read, save, check, sha
from evaluate import DOMAINS
from evaluation import controls, development, linked
from ops.report import attempt


def reproduce(folder):
    done = read(folder / "complete.json")
    check(
        done["split"] == "development"
        and done["files"] == {k: sha(folder / k) for k in ("aggregate.json", "rows.json")},
        "completion receipt",
    )
    a = read(folder / "aggregate.json")
    rows = read(folder / "rows.json")
    check(a["world"] == 8 and a["split"] == "development" and a["precision"] == "bf16", "protocol")
    # Re-shard on CPU. The statistic must be invariant to rank assignment.
    parts = [dict(a["linked"], rank=i, records=rows["linked"][i::8]) for i in range(8)]
    control = a["checkpoint"].get("model") == "controls"
    fresh = (controls if control else linked).linked_aggregate(parts)
    if not control and "head_off" not in a["linked"]:
        check(
            a["checkpoint"]["evaluator"]
            == "0ece01521f8de447570ccac49346e1d7511e2b4b24f102b626318583d13fca7f"
            and not fresh.pop("head_off", False),
            "unexpected legacy scorer",
        )
        # The frozen 52c103e scorer predates the exact and first-token contrasts.
        fresh["paired"] = {
            k: v for k, v in fresh["paired"].items() if k.endswith(("_causal_nll", "_masked_nll"))
        }
    records = fresh.pop("records")
    check(fresh == a["linked"] and records == rows["linked"], "linked score")
    if "language" in a:
        check(not a["language"]["retrieve"] and a["language"]["span"] == 16384, "wrong panel")
        parts = [dict(a["language"], rank=i, rows=rows["language"][i::8]) for i in range(8)]
        scored = (controls if control else development).aggregate(parts)
        if fresh.get("head_off"):
            from evaluation.score_checkpoint import _head_effect

            scored["head_off_minus_live_nll"] = _head_effect(scored["rows"])
        check(scored.pop("rows") == rows["language"] and scored == a["language"], "language score")
    return a, rows


def effects(a, b):
    # Paired within domain. Each suffix has exactly 256 scored tokens.
    def identity(rows):
        return [
            (r["domain"], r["id"], r["suffix"], r["bytes"], r["tokens"], r["source"]) for r in rows
        ]

    check(len(a) == len(b) == 256 and identity(a) == identity(b), "unpaired language documents")
    ids = np.random.default_rng(77).integers(0, 64, size=(4, 10000, 64))

    def summary(f):
        matrix = np.array(
            [[f(x, y) for x, y in zip(a, b, strict=True) if x["domain"] == d] for d in DOMAINS]
        )
        check(matrix.shape == (4, 64) and np.isfinite(matrix).all(), "invalid rows")
        means = matrix[np.arange(4)[:, None, None], ids].mean((0, 2))
        return dict(
            estimate=float(matrix.mean()),
            ci95=np.quantile(means, [0.025, 0.975]).tolist(),
            domains=dict(zip(DOMAINS, matrix.mean(1).tolist(), strict=True)),
        )

    return dict(
        long_nll=summary(lambda x, y: x["long"]["nll"] - y["long"]["nll"]),
        short_nll=summary(lambda x, y: x["short"]["nll"] - y["short"]["nll"]),
        change_in_context_benefit=summary(
            lambda x, y: x["short"]["nll"] - x["long"]["nll"] - y["short"]["nll"] + y["long"]["nll"]
        ),
    )


def collect(private, name, *, linked_baseline=False):
    p, spec, receipt = attempt(private, name)
    check(spec["kind"] == "score", "job type")
    overall = read(p / "complete.json")
    idx = read(p / "index.json")
    entries = idx["entries"]
    check(
        idx["split"] == overall["split"] == "development"
        and idx["language"] == spec["language"]
        and idx["oracle"] == spec["oracle"]
        and idx.get("head_off_requested", False) == spec.get("head_off", False)
        and len(entries) == len(spec["checkpoints"]),
        "index",
    )
    files = {"index.json": sha(p / "index.json")}
    results = []
    rows = []
    for i, (entry, ref) in enumerate(zip(entries, spec["checkpoints"], strict=True)):
        path = p / f"{i:03d}"
        check(
            entry["directory"] == path.name
            and entry["complete"] == sha(path / "complete.json")
            and entry["aggregate"] == sha(path / "aggregate.json"),
            "index entry",
        )
        files[path.name + "/complete.json"] = entry["complete"]
        a, r = reproduce(path)
        checkpoint = a["checkpoint"]
        check(
            entry["checkpoint"] == checkpoint
            and checkpoint["sha256"] == read((private / ref).with_suffix(".json"))["sha256"],
            "checkpoint",
        )
        check(
            a["linked"]["oracle"] == spec["oracle"] and ("language" in a) == spec["language"],
            "condition",
        )
        if results:
            check(
                checkpoint["evaluator"] == results[0]["checkpoint"]["evaluator"], "mixed evaluators"
            )
        results.append(a)
        rows.append(r)
    check(files == overall["files"], "index digest")
    context = []
    comparisons = []
    if idx["language"]:
        for i, a in enumerate(rows):
            compared = [dict(r, long=r["short"]) for r in a["language"]]
            context.append(effects(compared, a["language"])["long_nll"])
            for j in range(i):
                comparisons.append(
                    dict(x=i, y=j, x_minus_y=effects(a["language"], rows[j]["language"]))
                )
    adjunct = {}
    if linked_baseline:
        from .linked_delta import linked_effects

        check(results[0]["checkpoint"]["arm"] == "obj-a0r0-s42", "wrong linked reference")
        adjunct["linked_vs_reference"] = {
            results[i]["checkpoint"]["arm"]: linked_effects(rows[i]["linked"], rows[0]["linked"])
            for i in range(1, len(results))
        }
        adjunct["linked_bootstrap"] = dict(
            draws=10000, seed=42, unit="document", strata=["domain", "task"]
        )
    return dict(
        **adjunct,
        receipt=receipt,
        measurements=results,
        context_short_minus_long=context,
        contrasts=comparisons,
        bootstrap=dict(draws=10000, seed=77, strata=list(DOMAINS), unit="document"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--linked-baseline", action="store_true")
    args = cli.parse_args()
    save(args.out, collect(args.private, args.name, linked_baseline=args.linked_baseline))
