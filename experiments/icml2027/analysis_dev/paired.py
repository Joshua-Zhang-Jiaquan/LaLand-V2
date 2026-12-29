"""Recheck and compare frozen phase A probes without exporting case-level data."""

import argparse
from pathlib import Path
import hashlib
import numpy as np

from data import check, read, sha, save
from evaluate import panel, probe
from evaluation.interventions import MODES


def interval(a, ids):
    check(a.shape == (2, 20, 2) and np.isfinite(a).all(), "bad pairing")
    per_doc = a.mean(-1)
    samples = per_doc[np.arange(2)[:, None, None], ids].mean((0, 2))
    return dict(estimate=float(a.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist())


def collect(root, dev):
    complete = read(root / "complete.json")
    check(
        complete["split"] == "development"
        and all(sha(root / f) == complete["files"][f] for f in ("trials.json", "diagnostic.json")),
        "changed results",
    )
    a = read(root / "diagnostic.json")
    check(
        a["checkpoint"] == complete["checkpoint"] and a["repeats_per_document"] == 2, "wrong panel"
    )
    rows = read(root / "trials.json")
    metrics = {
        k: np.full((2, 20, 2), np.nan)
        for k in (
            "nll",
            "forced_effect",
            "live_minus_linear_only",
            "selected",
            "region",
            "exact",
            "oracle_exact",
            "copy_possible",
            "answer_span_present",
        )
    }
    check(len(rows) == 80, "incomplete binding set")
    for item in rows:
        d = ("english", "chinese").index(item["domain"])
        j, k = item["id"], item["repeat"]
        check(
            0 <= j < 20
            and k in (0, 1)
            and item["binding_seed"] == 4200 + 100 * d + j + 10000 * k
            and item["reveal_seed"] == 9000 + 20 * d + j + 10000 * k,
            "random streams",
        )
        cases = item["cases"]
        inputs, targets, pos = probe(dev[d, j], 16384, j, item["binding_seed"])
        for i, name in enumerate(("intact", "removed", "updated", "unrelated")):
            case = cases[name]
            check(
                case["prompt_sha256"] == hashlib.sha256(inputs[i]).hexdigest()
                and targets[i].tolist() == case["target"],
                "failed prompt identity",
            )
            for mode in MODES:
                v = case["results"][mode]
                check(
                    int(v["predicted"] == case["target"]) == v["exact"],
                    "incorrect generation tally",
                )
        clean = cases["intact"]
        result = clean["results"]
        pages = clean["selected"]
        check(
            len(pages) == len(set(pages)) == 2
            and all(0 <= i < len(inputs[0]) // 16 - 1 for i in pages),
            "wrong selected pair",
        )
        # Only the two actually selected distant pages. Target membership is
        # post hoc. No target informs lookup or the input to a live decoder.
        tokens = inputs[0].reshape(-1, 16)[pages]
        target = targets[0]
        possible = all(x in tokens for x in target)
        span = bool(
            np.any(
                np.all(
                    np.lib.stride_tricks.sliding_window_view(tokens, 4, axis=1) == target, axis=-1
                )
            )
        )
        check((pos // 16 in pages) == bool(clean["hit"]), "hit")
        values = dict(
            nll=result["learned"]["nll"],
            live_minus_linear_only=result["learned"]["nll"] - result["linear_only"]["nll"],
            forced_effect=result["wrong"]["nll"] - result["oracle"]["nll"],
            selected=clean["hit"],
            region=clean["region_hit"],
            exact=result["learned"]["exact"],
            oracle_exact=result["oracle"]["exact"],
            copy_possible=int(possible),
            answer_span_present=int(span),
        )
        for name, v in values.items():
            metrics[name][d, j, k] = v
    check(
        all(np.isfinite(z).all() for z in metrics.values()), "missing document, repeat or condition"
    )
    return a["checkpoint"], metrics


def phase_a(private, pilot, names):
    dev = panel(pilot)
    ids = np.random.default_rng(42).integers(0, 20, size=(2, 10000, 20))
    result = dict(
        split="development",
        documents=40,
        bindings=80,
        draws=10000,
        seed=42,
        measurements={},
        comparisons={},
    )
    arms = {}
    for name in names:
        identity, m = collect(private / "results" / name, dev)
        source = identity["evaluator"]
        if arms:
            check(result["evaluator"] == source, "different scorer")
        result["evaluator"] = source
        check(name == f"diag-{identity['arm'].lower()}{identity['step']}", "checkpoint")
        arms[name] = m
        result["measurements"][name] = dict(
            checkpoint=identity["sha256"],
            means={k: float(v.mean()) for k, v in m.items()},
            intervals={k: interval(v, ids) for k, v in m.items()},
        )
    for b, a in zip(names[1:], names):
        result["comparisons"][b + "_minus_" + a] = {
            k: interval(arms[b][k] - arms[a][k], ids) for k in arms[b]
        }
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for key in ("private", "pilot", "out"):
        a.add_argument("--" + key, type=Path, required=True)
    a.add_argument("--endpoint", action="store_true")
    args = a.parse_args()
    names = ["diag-a128", "diag-b128", "diag-b4736"]
    if args.endpoint:
        names.append("diag-b8834")
    save(args.out, phase_a(args.private, args.pilot, names))
