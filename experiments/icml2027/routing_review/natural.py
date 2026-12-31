"""Compare two posting allocations on every committed natural-text continuation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from adaptive_postings import reader as early, training as before
from data import check
from distant_sums.reader import load
from evaluation.development import score_suffix
from one_index import training as original, reader as first
from one_index.text import CommonPrefix
import shared_text
from qwen4b import diagnostic
from evaluation import development as scoring
from shared_text import report, texts, verify

from . import header

POLICIES = ("native", "conditional", "bigrams_deferred", "unigrams_deferred")


def readers():
    from adaptive_postings.unigram import reader as late, training as after

    return (first, early, late), (original, before, after)


def movements(native, provisional, final, info):
    ordered = (native != final).any(-1)
    reorder = ordered & (native == final.flip(-1)).all(-1)
    changed = (native != provisional).any(-1)
    check(
        not (info["failed"] & info["redirected"]).any()
        and torch.equal(info["attempted"], info["failed"] | info["redirected"])
        and torch.equal(~info["attempted"], info["bypassed"])
        and torch.equal(
            (provisional != final).any(-1) & info["attempted"], info["redirected"]
        )
        and not (info["bypassed"] & ordered).any(),
        "inconsistent adaptive decision",
    )
    counts = dict(
        changed=ordered,
        changed_set=ordered & ~reorder,
        reorder=reorder,
        provisional_changed=changed,
        restored=info["bypassed"] & changed,
        failed_changed=info["failed"] & ordered,
        redirected_changed=info["redirected"] & ordered,
        **{k: info[k] for k in ("attempted", "bypassed", "failed", "redirected")},
    )
    return Counter({k: int(v.sum()) for k, v in counts.items()})


@torch.inference_mode()
def paired(models, selectors, seq):
    check(
        len(models) == 4
        and len(selectors) == 3
        and seq.shape[0] == 1
        and seq.size(1) % 32 == 0
        and seq.size(1) > 256,
        "wrong readers or source",
    )
    prefix = seq[:, :-256]
    carry = models[0].commit(prefix)
    history = seq.int().view(1, -1, 16)
    cuts = torch.arange(history.size(1) - 16, history.size(1), 2, device=seq.device)
    scores, addresses = [], []
    for net in models:
        proxy = CommonPrefix(net, prefix, carry)
        scores.append(score_suffix(proxy, seq, head_off=True)[0])
        addresses.append(proxy.pages)
    a, b, c = selectors[0].decide(history, cuts)
    check(
        torch.equal(a, addresses[0]) and torch.equal(c, addresses[1]),
        "original address mismatch",
    )
    tallies = {"conditional": Counter(changed=int((a != c).any(-1).sum()))}
    for index, selector in enumerate(selectors[1:], 2):
        info = {}
        native, provisional, final = selector.decide(history, cuts, info)
        check(
            torch.equal(native, a) and torch.equal(final, addresses[index]),
            "adaptive address mismatch",
        )
        if index == 3:
            check(
                torch.equal(b, provisional)
                and torch.equal(
                    final, torch.where(info["attempted"].unsqueeze(-1), c, a)
                ),
                "unigram decisions differ between implementations",
            )
        tallies[POLICIES[index]] = movements(native, provisional, final, info)
    for i in range(4):
        for j in range(i):
            if torch.equal(addresses[i], addresses[j]):
                check(scores[i] == scores[j], "different scores for identical pairs")
    return scores, tallies


def bootstrap(records):
    """Whole documents, four per domain. Recompute target-byte denominators at each draw."""
    check(tuple(records) == POLICIES, "missing or unordered control")
    meta = [m for m, _ in records["native"]]
    check(
        len(meta) == 16 and all([m for m, _ in r] == meta for r in records.values()),
        "misaligned documents",
    )
    domains = tuple(shared_text.BYTES)
    sets = [[i for i, r in enumerate(meta) if r["domain"] == d] for d in domains]
    check(all(len(u) == 4 for u in sets), "unbalanced documents")
    size = np.array([r["nbytes"] for r in meta], dtype=np.float64)
    losses = np.array(
        [
            [[v[k] for k in ("nll", "head_off_nll")] for _, v in pairs]
            for pairs in records.values()
        ],
        dtype=np.float64,
    )
    check(
        (size > 0).all()
        and np.isfinite(size).all()
        and (losses > 0).all()
        and np.isfinite(losses).all(),
        "invalid sizes or scores",
    )
    nats = (losses[0:1] - losses[1:]) * diagnostic.TARGET / np.log(2)
    rng = np.random.default_rng(42)
    points = np.zeros((3, 2))
    draws = np.zeros((3, 10000, 2))
    for group in sets:
        idx = rng.choice(group, size=(10000, 4), replace=True)
        points += nats[:, group].sum(1) / size[group].sum() / len(sets)
        draws += nats[:, idx].sum(2) / size[idx].sum(1)[None, :, None] / len(sets)
    bands = np.quantile(draws, [0.025, 0.975], axis=1)
    return {
        policy: {
            mode: dict(gain=float(points[i, j]), interval=bands[:, i, j].tolist())
            for j, mode in enumerate(("live", "without_pointer"))
        }
        for i, policy in enumerate(POLICIES[1:])
    }


@torch.inference_mode()
def evaluate(subset, checkpoint, expected):
    verify(subset)
    variants, selectors = readers()
    native, identity = load(checkpoint, expected, 16384)
    bindings = header(
        identity,
        expected,
        policy=[v.VERSION for v in variants],
        files=[
            __file__,
            shared_text.__file__,
            diagnostic.__file__,
            scoring.__file__,
            *[
                p
                for d in (
                    Path(early.__file__).parent,
                    Path(variants[-1].__file__).parent,
                )
                for p in sorted(d.glob("*.py"))
            ],
        ],
    )
    # The inherited scorer also supports a different panel of 512 linked
    # questions. Record its implementation, without assigning those cases
    # to this fixed set of sixteen ordinary texts.
    ancestor = bindings.pop("parent")
    ancestor.pop("texts")
    bindings.update(scorer=ancestor, panel=shared_text.PANEL)
    models = [native, *[v.view(native) for v in variants]]
    records = {name: [] for name in POLICIES}
    counts = {name: Counter() for name in POLICIES[1:]}
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, (meta, seq) in enumerate(subset, 1):
            scores, changed = paired(
                models, selectors, torch.tensor([seq], dtype=torch.long)
            )
            for k, v in zip(POLICIES, scores, strict=True):
                records[k].append((meta, v))
            for k, r in changed.items():
                counts[k].update(r)
            print(i, "documents checked", file=sys.stderr, flush=True)
    result = {}
    for name, rows in records.items():
        on, off = [
            report([(m, v[key]) for m, v in rows]) for key in ("nll", "head_off_nll")
        ]
        result[name] = dict(**on, copy_off=off)
        if name in counts:
            result[name]["routing"] = dict(counts[name])
    effects = bootstrap(records)
    for key in POLICIES[1:]:
        for mode, sub in (("live", None), ("without_pointer", "copy_off")):

            def bpb(r):
                return (r if sub is None else r[sub])["macro_bpb"]

            check(
                abs(
                    bpb(result["native"])
                    - bpb(result[key])
                    - effects[key][mode]["gain"]
                )
                < 1.0e-10,
                "inconsistent per-domain byte aggregation",
            )
    return dict(
        split="development",
        binding=bindings,
        blocks=128,
        scores=result,
        draws=10000,
        gain_over_native=effects,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "primary", "base", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate(
        texts(args.pilot, args.primary, args.base), args.checkpoint, args.expected
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
