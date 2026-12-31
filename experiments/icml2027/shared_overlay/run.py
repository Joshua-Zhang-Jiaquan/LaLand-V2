"""Read verified CE traces, replay the two-expert predictor, publish aggregates only."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from suffix_cache import engine, oracle
from . import paired

check = engine.check


def paths(tokens, base):
    """Score the same causal candidate list for every reader and check each score."""
    check(
        tokens.shape == (16, 4096)
        and tokens.dtype.kind in "iu"
        and set(base) == set(paired.READERS),
        "invalid panel shape",
    )
    counts = Counter()
    peak = residual = 0.0
    values = {
        k: {"base": p, **{rule: np.empty_like(p) for rule in paired.RULES[1:]}}
        for k, p in base.items()
    }
    for key, per in base.items():
        check(
            per.shape == (16, 256) and per.dtype == np.float64, "invalid neural trace"
        )
    for i, seq in enumerate(tokens):
        y = seq[-256:]
        rows = engine.collect(seq)
        stats, earlier = engine.census(rows, len(seq), y)
        check(not earlier.any(), "impossible age")
        hits = sum(
            int(int(t) in dict(engine.distribution(engine.winners(r))))
            for t, r in zip(y, rows, strict=True)
        )
        check(
            stats["correct"] == hits and hits <= stats["active"] <= 256,
            "coverage mismatch",
        )
        counts.update(stats)
        for key, p in base.items():
            scores, err = engine.score(p[i], y, rows)
            expected, truth = oracle.audit(seq, p[i])
            check(
                rows == expected
                and np.isfinite(scores).all()
                and np.max(np.abs(scores - truth)) < 1e-10
                and 0 <= err < 1e-9,
                "prefix replay mismatch",
            )
            check(
                scores[2].sum()
                <= min(scores[0].sum(), p[i].sum()) + np.log(2.0) + 1e-9,
                "two-expert bound failed",
            )
            peak = max(peak, float(np.abs(scores - truth).max()))
            residual = max(residual, float(err))
            for name, s in zip(paired.RULES[1:], scores, strict=True):
                values[key][name][i] = s
    activity = {k: int(v) for k, v in counts.items()}
    activity.update(
        active=int(counts["active"]),
        correct=int(counts["correct"]),
        missed=int(counts["active"] - counts["correct"]),
        inactive=4096 - int(counts["active"]),
    )
    return values, dict(
        coverage=activity,
        documents=16,
        targets=4096,
        trajectories=48,
        max_abs_loss=peak,
        max_abs_product_residual=residual,
    )


def history(meta, native, terms, previous, summary):
    """Authenticate old means and report the rounding from FP64 term accumulation."""
    old = {
        k: np.repeat(
            np.asarray([row[k] for row in native[k]], dtype=np.float64)[:, None],
            256,
            axis=1,
        )
        for k in paired.READERS
    }
    grid = {k: {s: t for s in paired.RULES} for k, t in old.items()}
    matched = paired.summarize(meta, grid)
    rounding = {}
    for k in paired.READERS:
        r = matched["scores"][k]["base"]
        pub = previous["models"]["Qwen3.5-4B" if k == "Qwen" else k]
        check(
            abs(r["mean"] - pub["bpb"]) < 1e-12
            and np.abs(np.subtract(r["ci95"], pub["ci95"])).max() < 1e-12,
            "published baseline changed",
        )
        d = float(np.abs(terms[k]["base"].mean(axis=1) - old[k][:, 0]).max())
        change = summary["scores"][k]["base"]["mean"] - r["mean"]
        check(d < 1e-5 and abs(change) < 1e-5, "native score discrepancy")
        rounding[k] = dict(
            max_abs_document_nats=d, delta_bpb=change, published_bpb=pub["bpb"]
        )
    prior = previous["differences"]["F2_minus_Qwen3.5-4B"]
    gap = matched["gaps"]["base"]
    check(
        abs(gap["mean"] - prior["change"]) < 1e-12
        and np.abs(np.subtract(gap["ci95"], prior["ci95"])).max() < 1e-12
        and gap["positive"] == prior["higher"]
        and gap["negative"] == prior["lower"],
        "published gap changed",
    )
    return rounding


def run(pilot, primary, base, archive, folder, qwen, f2):
    import torch
    from shared_text import texts, PANEL
    from shared_overlay_verify import verify
    from donor_65.members import read, sha
    from . import capture

    torch.set_num_threads(1)
    data = texts(pilot, primary, base)
    meta = [m for m, _ in data]
    prior = read(
        capture.HERE.parent / "shared_interruption/paired-9728.json", capture.ORIGINAL
    )
    ce, native = {}, {}
    pins = {"Qwen": qwen, "F2": f2}
    for key, pin in pins.items():
        matrices, parent, observed = capture.collect(
            key, data, archive, folder / key, pin
        )
        check(observed == pin, "changed trace")
        ce.update(matrices)
        native.update({s: parent for s in matrices})
    values, audit = paths(np.asarray([seq for _, seq in data]), ce)
    summary = paired.summarize(meta, values)
    audit["independent_positive_lower"] = verify(meta, values, summary)
    audit["rounding"] = history(meta, native, values, prior["results"], summary)
    sources = ["shared_overlay/" + p for p in ("capture.py", "paired.py", "run.py")]
    sources.append("shared_overlay_verify/__init__.py")
    sources += ["suffix_cache/" + p for p in ("index.py", "engine.py", "oracle.py")]
    binding = dict(
        split="development",
        step=9728,
        panel=PANEL,
        history=capture.ORIGINAL,
        protocol=capture.PROTOCOL,
        receipts=pins,
        files={p: sha(capture.HERE.parent / p) for p in sources},
    )
    return dict(binding=binding, audit=audit, results=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "primary", "base", "archive", "folder"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("qwen", "f2"):
        p.add_argument("--" + name, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), allow_nan=False, indent=2, sort_keys=True
        )
    )
