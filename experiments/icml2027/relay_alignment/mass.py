"""Cross copy mass with source allocation on matched prefix histories."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_postings.unigram import reader as adaptive
from architecture.copy_read import Terms, CopyHead
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from one_index import development as original

from . import effects, reader, study

NLL_TOLERANCE = 1e-5
TERMS = (
    "original",
    "ranking",
    "mass",
    "joint",
    "copy0",
    "copy1",
    "p_target0",
    "p_target1",
)
FACTORS = (
    "total_gain",
    "gain_ranking_fixed_mass",
    "gain_mass_fixed_ranking",
    "interaction",
    "ranking_symmetric",
    "mass_symmetric",
    "mass_shift",
    "pointer_target_shift",
)


def cross(raw, h, read, cut, gate, pointer):
    """Use the production mixture, including grouping repeated token IDs."""
    terms = Terms(pointer.pointer, gate.log_keep, gate.log_copy)
    fixed = SimpleNamespace(terms=lambda *_: terms)
    return CopyHead.combine(fixed, raw, h, read, cut)


@torch.inference_mode()
def decompose(m, bundles, target, prior):
    n = len(target)
    check(n in (3, 4) and m.cfg.decoder == "ar", "unexpected answer")
    original_bundle, alt = (bundles[name] for name in ("actual", "intermediate"))
    base_read, read = original_bundle[2][5], alt[2][5]
    check(
        all(torch.equal(a, b) for a, b in zip(base_read[:3], read[:3], strict=True)),
        "address changed",
    )
    y = target.new_full((1, 1, 32), m.cfg.mask_id)
    rows = []
    for k in range(n):
        left, right = (
            m.denoise(y, y.new_ones((1, 1)), *b)[0] for b in (original_bundle, alt)
        )
        cut = (slice(None), 0, k)
        check(
            torch.equal(left[..., : m.cfg.d_model], right[..., : m.cfg.d_model]),
            "decoder changed",
        )
        raw = m.logits(left[cut])
        check(
            torch.equal(raw, m.logits(right[cut])) and torch.isfinite(raw).all(),
            "vocabulary changed",
        )
        pair = (m.copy_head.terms(left, base_read), m.copy_head.terms(right, read))
        logits = [cross(raw, left, base_read, cut, g, p) for g in pair for p in pair]
        for index, h, bundle in ((0, left, original_bundle), (3, right, alt)):
            check(
                torch.equal(logits[index], m.score_slots(h, bundle[2], cut)),
                "mixture changed",
            )
        # The new label enters only here. Each subsequent pair gets the same next input.
        truth = target[k : k + 1]
        nll = F.cross_entropy(torch.cat(logits), truth.expand(4), reduction="none")
        mass = [r.log_copy[cut].exp().item() for r in pair]
        mask = (base_read.ids[:, 0, :] == truth) & base_read.valid[:, 0, :]
        probs = [r.pointer[cut].exp()[mask].sum().item() for r in pair]
        rows.append(nll.tolist() + mass + probs)
        y[0, 0, k] = target[k]
    a = np.asarray(rows)
    check(
        a.shape == (n, 8)
        and np.isfinite(a).all()
        and np.min(a) >= 0
        and (a[:, 4:] <= 1.00001).all(),
        "invalid cross",
    )
    for j, name in ((0, "actual"), (3, "intermediate")):
        check(
            abs(prior[name]["causal_nll"] - a[:, j].mean()) <= NLL_TOLERANCE
            and abs(prior[name]["first_nll"] - a[0, j]) <= NLL_TOLERANCE,
            "diagonal does not match linked panel",
        )
    return a


def factors(x):
    check(x.shape[-1] == len(TERMS) and np.isfinite(x).all(), "invalid terms")
    a, b, c, d, g, h, p, q = np.moveaxis(x, -1, 0)
    total = a - d
    ranking = a - b
    gate = a - c
    interaction = total - ranking - gate
    rank_avg = 0.5 * (ranking + c - d)
    gate_avg = 0.5 * (gate + b - d)
    check(
        np.allclose(total, rank_avg + gate_avg, rtol=1e-10, atol=1e-10),
        "effect attribution failed",
    )
    return np.stack(
        [total, ranking, gate, interaction, rank_avg, gate_avg, h - g, q - p], axis=-1
    )


def aggregate(packets, first=False):
    """No-op rows contribute zero paired differences and their entire denominator."""
    check(
        [d[0]["domain"] for d in packets] == ["english"] * 4 + ["chinese"] * 4
        and len({(d[0]["domain"], d[0]["id"]) for d in packets}) == 8
        and all(len(r) == 16 for _, r in packets),
        "incomplete panel",
    )
    denominators = []
    effects_per_doc = []
    accepted = []
    count = 0
    for _, scores in packets:
        z = np.zeros(len(FACTORS))
        denom = 0
        for n, values in scores:
            check(n in (3, 4), "wrong denominator")
            denom += 1 if first else n
            if values is not None:
                count += 1
                a = np.asarray(values)
                check(a.shape == (n, len(TERMS)), "wrong crossover")
                active = a[:1] if first else a
                accepted.append(active)
                z += factors(active).sum(0)
        denominators.append(denom)
        effects_per_doc.append(z)
    check(count > 0, "no eligible questions")
    denominators = np.asarray(denominators)
    effects_per_doc = np.asarray(effects_per_doc)
    draws = np.random.default_rng(42).integers(4, size=(10000, 2, 4))
    draws[:, 1] += 4
    index = draws.reshape(-1, 8)
    dist = effects_per_doc[index].sum(1) / denominators[index].sum(1)[:, None]
    ci = np.quantile(dist, [0.025, 0.975], axis=0)
    pooled = effects_per_doc.sum(0) / denominators.sum()
    all_active = np.concatenate(accepted)
    return dict(
        questions=128,
        eligible=count,
        targets=int(denominators.sum()),
        eligible_targets=len(all_active),
        eligible_means=dict(zip(TERMS, all_active.mean(0).tolist(), strict=True)),
        effects={
            name: dict(mean=float(pooled[i]), interval=ci[:, i].tolist())
            for i, name in enumerate(FACTORS)
        },
    )


def build(m, variant, meta, tokens, annotations, info, panel):
    if meta["task"] != "related":
        return dict(meta=meta, crosses=[])
    seed = 210000 + linked.LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
    prior = None
    offset = 0
    rows = []
    for j, (ann, (pair, cue, base), entry) in enumerate(
        zip(annotations, info, panel["rows"], strict=True)
    ):
        a, b = ann["answer"]
        prior = m.commit(linked._tensor(m, tokens[None, offset:a]), prior)
        offset = a
        if base["eligible"]:
            bundles = reader.prepare(m, variant, prior, seed + j, pair, cue)
            target = linked._tensor(m, tokens[a:b])
            values = decompose(m, bundles, target, entry["values"]).tolist()
        else:
            values = None
        rows.append([b - a, values])
    return dict(meta=meta, crosses=rows)


def validate(row, meta, info, panel):
    check(set(row) == {"meta", "crosses"} and row["meta"] == meta, "wrong question set")
    if meta["task"] != "related":
        check(row["crosses"] == [], "wrong task")
        return
    for (n, records), (_, _, expected), item in zip(
        row["crosses"], info, panel["rows"], strict=True
    ):
        check(
            n == expected["tokens"] and (records is not None) == expected["eligible"],
            "incorrect coverage",
        )
        if records is None:
            continue
        values = np.asarray(records)
        check(
            values.shape == (n, len(TERMS))
            and np.isfinite(values).all()
            and (values >= 0).all()
            and (values[:, 4:] <= 1.00001).all(),
            "invalid cross effects",
        )
        for i, method in [(0, "actual"), (3, "intermediate")]:
            metrics = item["values"][method]
            check(
                abs(float(values[:, i].mean()) - metrics["causal_nll"]) <= NLL_TOLERANCE
                and abs(float(values[0, i]) - metrics["first_nll"]) <= NLL_TOLERANCE,
                "wrong diagonal",
            )


@torch.inference_mode()
def evaluate(
    pilot,
    source,
    pin,
    expected,
    restoration,
    primary,
    primary_pin,
    private,
    checkpoint=None,
    receipt=None,
):
    registered, roster, prior = study.preflight(
        pilot, source, pin, expected, restoration
    )
    original_records, primary_chain = original.snapshot(primary, primary_pin, False)
    check(
        primary_chain.hexdigest() == primary_pin and registered == original_records[0],
        "incompatible primary scores",
    )
    baseline = effects.aggregate(original_records[1:], "related")
    header = dict(
        version="paired-copy-terms-v1",
        parent=registered,
        primary_receipt=primary_pin,
        analysis=digest([sha(__file__), sha(Path(__file__).parent / "COPY_MASS.md")]),
        tolerance=NLL_TOLERANCE,
    )
    writing = checkpoint is not None
    if writing:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "wrong private cache",
            )
            custody.emit(private / "bind.json", header)
    cache, chain = original.snapshot(private, receipt, writing)
    check(cache[0] == header, "wrong score binding")
    if writing:
        m, identity = load(checkpoint, expected, 16384)
        check(identity == registered["source"]["identity"], "different checkpoint")
        variant = adaptive.view(m)
    rows = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, ((meta, tokens, annotations), raw, panel) in enumerate(
            zip(roster, prior[1:], original_records[1:], strict=True), 1
        ):
            original.validate(raw, meta, annotations)
            info = study.verify_source(tokens, annotations, raw)
            study.verify_result(panel, meta, info)
            if i < len(cache):
                result = cache[i]
            else:
                check(writing, "incomplete replay")
                result = build(m, variant, meta, tokens, annotations, info, panel)
            validate(result, meta, info, panel)
            if i >= len(cache):
                path = private / original.FILES[i]
                custody.emit(path, result)
                check(custody.consume(chain, path) == result, "wrong response readback")
                print(
                    i,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            if meta["task"] == "related":
                rows.append((meta, result["crosses"]))
    rows.sort(key=lambda r: (linked.LANGUAGES.index(r[0]["domain"]), r[0]["id"]))
    full = aggregate(rows)
    check(
        full["eligible"] == baseline["eligible"]
        and full["targets"] == baseline["tokens"]
        and abs(
            full["effects"]["total_gain"]["mean"]
            - baseline["causal_nll"]["cue_gain"]["gain"]
        )
        <= NLL_TOLERANCE,
        "different endpoint",
    )
    return dict(
        registration=header,
        split="development",
        draws=10000,
        receipt=chain.hexdigest(),
        all_tokens=full,
        first=aggregate(rows, True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "source", "private", "primary"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--restoration", nargs=3, type=Path, required=True)
    for name in ("pin", "primary-pin", "expected"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--checkpoint", type=Path)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
