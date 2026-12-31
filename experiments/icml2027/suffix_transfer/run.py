"""Revalidate each 16K arm and transfer the unchanged continuation cache."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch

from donor_65.members import read, sha
from pointer_posterior import panel as original
from pointer_posterior.probability import trajectory
from suffix_cache.engine import N, check, collect, score, winners
from suffix_cache.oracle import audit
from window_gain import fractions, summary

HERE = Path(__file__).resolve().parent
PLAN = "ba2271ca4261cd12a19b2293bb72d8fa87ffa8415df5426a692015fa25129b05"
SOURCE = {
    "index.py": "97427656f56a8060c6edc73c964f3dcbaea15034cece4e2f04131d28394c5448",
    "engine.py": "f8ca663a2770f7c7dd655339ccd35dd28cdcf343dacec55f52bfd99fc611c555",
    "oracle.py": "142a596377a9d99bc5ea6a5be000a081f0621d3dd13a1566403e6e076f75951f",
}
PUBLIC = {
    "F1": "d3e15fd50a3a60553fc3e74882e0851850ebdd595e722f7fd416f747613c0485",
    "F2": "9bce17e6beb4a4b3fafabd96af6f9442c3bfbf91c311aeaa4c9e90f301b7a359",
}
DOMAINS = ("english", "chinese", "math", "qa")
DOCS = 236
HORIZONS = (4096, 16384)


def restore(root, pilot, archive, arm):
    expected = read(
        original.HERE / "evidence" / (arm.lower() + "-8834.json"), PUBLIC[arm]
    )
    binding, docs, prior, reference = original.material(root, pilot, archive, arm)
    saved, chain = original.parent.snapshot(
        archive / f"prob-2ptr-{arm}-8834", expected["receipt"], True
    )
    check(
        saved[0] == binding and len(saved) == DOCS + 1 and len(prior) == DOCS,
        "input binding",
    )
    check(
        original.registered.DOMAINS == DOMAINS and binding["split"] == "development",
        "prior population",
    )
    raw = np.stack(
        [original.unpack(n, item, prior[n]) for n, item in enumerate(saved[1:])]
    )
    means, info = original.stats.observations(raw, prior)
    evidence = original.stats.summary(means, info, original.registered.bootstrap())
    original.gate_check(reference, evidence)
    actual = dict(
        binding=binding,
        receipt=chain.hexdigest(),
        documents=DOCS,
        domains=4,
        targets=DOCS * N,
        seed=42,
        draws=10000,
        **evidence,
    )
    check(actual == expected, "previous results changed")
    base = raw[:, 0].reshape(DOCS, N)
    dual = np.stack([trajectory(t[0], t[1])[0]["static"] for t in raw]).reshape(DOCS, N)
    old = original.registered.assigned(prior)[0]
    original_means = {k: old[k][0].sum(1) / N for k in ("short", "native")}
    return np.stack(docs), base, dual, original_means


def contrasts(base, dual, old, loss, hit):
    check(
        base.shape == dual.shape == hit.shape == (DOCS, N)
        and hit.dtype == np.bool_
        and loss.shape == (DOCS, 2, 3, N),
        "unaligned panel",
    )
    out = dict(cue=base.mean(1), equal=dual.mean(1), **old)
    for i, n in enumerate((4, 16)):
        for j, policy in enumerate(("fixed", "static", "posterior")):
            out[f"{policy}_{n}"] = loss[:, i, j].mean(1)
    post = loss[:, 1, 2]
    delta = base - post
    block = delta.reshape(DOCS, 8, 32)
    out.update(
        gain=delta.mean(1),
        gain_equal=(dual - post).mean(1),
        gain_short=out["short"] - out["posterior_16"],
        gain_native=out["native"] - out["posterior_16"],
        iteration=out["static_16"] - out["posterior_16"],
        last_vs_fixed=out["fixed_16"] - out["posterior_16"],
        short_vs_fixed=out["fixed_4"] - out["posterior_4"],
        extra=out["posterior_4"] - out["posterior_16"],
        gain_correct=np.where(hit, delta, 0.0).mean(1),
        gain_elsewhere=np.where(~hit, delta, 0.0).mean(1),
        first=block[:, :, 0].mean(1),
        later=block[:, :, 1:].mean((1, 2)),
    )
    check(
        np.allclose(
            out["gain_correct"] + out["gain_elsewhere"], out["gain"], rtol=0, atol=1e-12
        )
        and np.allclose(
            (out["first"] + 31 * out["later"]) / 32, out["gain"], rtol=0, atol=1e-12
        ),
        "component sum mismatch",
    )
    return out


def summarize(rows):
    check(
        rows
        and all(x.shape == (DOCS,) and np.isfinite(x).all() for x in rows.values()),
        "incomplete contrast",
    )
    matrix = np.stack(list(rows.values()), axis=1).reshape(4, 59, -1)
    rng = np.random.default_rng(42)
    sims = sum(fractions(59, rng) @ x for x in matrix) / 4
    results = {}
    for j, key in enumerate(rows):
        x = matrix[:, :, j]
        leave_one = x.mean() + (x.mean(1, keepdims=True) - x) / (4 * 58)
        leave_group = (x.mean() * 4 - x.mean(1)) / 3
        results[key] = dict(
            **summary(x, sims[:, j], DOMAINS),
            median=float(np.median(x)),
            positive=int((x > 1e-12).sum()),
            negative=int((x < -1e-12).sum()),
            ties=int((np.abs(x) <= 1e-12).sum()),
            omit_one_document=[float(leave_one.min()), float(leave_one.max())],
            omit_one_domain=dict(zip(DOMAINS, leave_group.tolist(), strict=True)),
        )
    return results


def analyze(arms):
    ids = arms["F2"][0]
    check(
        ids.shape == (DOCS, 16384) and np.array_equal(ids, arms["F1"][0]),
        "unpaired readers",
    )
    frame = {a: np.zeros((DOCS, 2, 3, N), dtype=np.float64) for a in PUBLIC}
    coverage = {}
    hit = np.zeros((DOCS, N), dtype=bool)
    difference = gap = 0.0
    for h, width in enumerate(HORIZONS):
        active = np.zeros((DOCS, N), dtype=bool)
        correct = np.zeros_like(active)
        for i, doc in enumerate(ids[:, -width:]):
            y = doc[-N:]
            rows = collect(doc)
            for t, row in enumerate(rows):
                active[i, t] = bool(row)
                correct[i, t] = any(q[1] == int(y[t]) for q in winners(row))
            for arm in PUBLIC:
                base = arms[arm][1][i]
                pred, err = score(base, y, rows)
                naive, ref = audit(doc, base)
                check(
                    naive == rows and np.allclose(pred, ref, rtol=0, atol=1e-10),
                    "independent check",
                )
                frame[arm][i, h] = pred
                gap = max(gap, float(err))
                difference = max(difference, float(np.max(np.abs(pred - ref))))
        stats = {}
        for tag, z in (
            ("all", slice(None)),
            *((k, slice(i * 59, (i + 1) * 59)) for i, k in enumerate(DOMAINS)),
        ):
            stats[tag] = dict(
                targets=int(active[z].size),
                active=int(active[z].sum()),
                correct=int(correct[z].sum()),
                hit_fraction=float(correct[z].mean()),
                abstain_fraction=float(1 - active[z].mean()),
            )
        coverage[str(width)] = stats
        if h:
            hit = correct
    values = {arm: contrasts(*arms[arm][1:], frame[arm], hit) for arm in PUBLIC}
    diffs = {
        k: values["F1"][k] - values["F2"][k]
        for k in ("cue", "equal", "posterior_4", "posterior_16")
    }
    diffs["gain_F2_minus_F1"] = values["F2"]["gain"] - values["F1"]["gain"]
    output = {k: summarize(x) for k, x in values.items()}
    paired = summarize(diffs)
    flags = {
        arm: all(e[k]["ci95"][0] > 0 for k in ("gain", "gain_equal"))
        for arm, e in output.items()
    }
    return dict(
        coverage=coverage,
        readers=output,
        contrasts=paired,
        decision=dict(
            transfer=flags,
            common=all(flags.values()),
            reader_gap=paired["posterior_16"]["ci95"][0] > 0,
            iteration={arm: v["iteration"]["ci95"][0] > 0 for arm, v in output.items()},
            longer={arm: v["extra"]["ci95"][0] > 0 for arm, v in output.items()},
        ),
        audit=dict(
            indexed_suffixes=DOCS * 2,
            independent_scans=DOCS * 4,
            absolute_loss_error=difference,
            max_abs_log_product_residual=gap,
        ),
    )


def run(root, pilot, archive):
    torch.set_num_threads(1)
    check(
        sha(HERE / "DESIGN.md") == PLAN
        and all(
            sha(HERE.parent / "suffix_cache" / f) == pin for f, pin in SOURCE.items()
        ),
        "source change",
    )
    arms = {a: restore(root, pilot, archive, a) for a in PUBLIC}
    return dict(
        protocol=PLAN,
        source=SOURCE,
        analysis=sha(Path(__file__)),
        priors=PUBLIC,
        split="development",
        step=8834,
        seed=42,
        draws=10000,
        documents=DOCS,
        targets=DOCS * N,
        domains=list(DOMAINS),
        **analyze(arms),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "archive"):
        p.add_argument("--" + k, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), allow_nan=False, sort_keys=True, indent=2
        )
    )
