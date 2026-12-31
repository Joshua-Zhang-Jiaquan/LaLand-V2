"""Collateral causal NLL of a virtual cue relative to the same adaptive reader.

Vetoed blocks are exact zeros in every paired contrast. Native lexical vs
adaptive addressing is a separate comparison. No stand-alone perplexity is
inferred from the subset on which the proposed reading changes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_postings.unigram import reader as adaptive
from cycle_four import layout
from data import check, sha
from distant_sums.reader import load
from evaluation.long_context import digest
from remote_cues import intervention
from remote_cues.__main__ import verified
from remote_cues.summary import DOMAINS, DRAWS, N

from . import MODES, coverage, reader

COVERAGE = "c4fc703a717296c7584e30d064ebedc0faed81e519cd01fd6eb91b19985fbd9a"


def decisions(docs):
    path = Path(__file__).parent / "evidence" / "coverage.json"
    check(sha(path) == COVERAGE, "different coverage")
    prior = json.loads(path.read_text())
    check(len(docs) == len(DOMAINS) * N, "incomplete development panel")
    cuts = torch.arange(1008, 1024, 2)
    proof = []
    accepted = {}
    for d, name in enumerate(DOMAINS):
        counts = dict(documents=0, eligible=0)
        for i in range(0, N, 4):
            start, stop = d * N + i, d * N + min(i + 4, N)
            tokens = torch.from_numpy(np.asarray(docs[start:stop], dtype="int32")).view(
                -1, 1024, 16
            )
            items = coverage.decide(tokens, cuts)
            proof.append([v.tolist() for v in items])
            for j in range(stop - start):
                mask = items[1][j]
                if mask.any():
                    counts["eligible"] += int(mask.sum())
                    counts["documents"] += 1
                    accepted[start + j] = tuple(v[j : j + 1].clone() for v in items[:3])
        check(
            all(prior["natural"][name][k] == v for k, v in counts.items()),
            "changed eligibility",
        )
    check(digest(proof) == prior["decision_digest"], "changed decisions on text")
    return accepted


@torch.inference_mode()
def scores(m, variant, x, decision):
    selected, active, cue = decision
    check(
        x.ndim == 2 and x.size(0) == 1 and active.size(0) == 1 and active.any(),
        "expected one active document",
    )
    suffix = active.numel() * 32
    prefix = m.commit(x[:, :-suffix])
    clean = x[:, -suffix:].reshape(1, -1, 32)
    rot = m.rotation(clean, x.size(1) - suffix)
    plan, bank, chosen, _, _ = variant.prepare(clean, rot, False, False, prefix)
    matched, virtual = reader.propose(bank)
    check(
        torch.equal(chosen, selected)
        and torch.equal(active, matched)
        and torch.equal(virtual, cue),
        "failed to reproduce text intervention",
    )
    # Recompute the second order using exactly the same prefix and input.
    order = torch.where(active[..., None], selected.flip(-1), selected)
    other_plan, other_bank, forced, _, _ = m.prepare(
        clean, rot, False, False, prefix, diagnostics={"force": order}
    )
    check(
        torch.equal(order, forced)
        and torch.equal(other_bank[5].recent, bank[5].recent),
        "failed text swap",
    )
    reverse = torch.where(active[..., None], reader.reverse(cue), cue)
    base = (rot, plan, bank)
    other = (rot, other_plan, other_bank)
    bundles = dict(
        actual=base,
        intermediate=reader.substitute(base, cue),
        swapped=other,
        both=reader.substitute(other, cue),
        reversed=reader.substitute(base, reverse),
    )
    keep = torch.ones_like(active)
    out = {}
    control = {"intermediate": "actual", "both": "swapped", "reversed": "actual"}
    hidden = {}
    for mode in MODES:
        bundle = bundles[mode]
        h, _, mass = m.denoise(clean, clean.new_ones(active.shape), *bundle)
        check(torch.isfinite(mass).all(), "nonfinite attention mass")
        hidden[mode] = h[..., : m.cfg.d_model]
        out[mode] = intervention.losses(m, h, bundle[2], clean, keep)
        check(
            torch.equal(out[mode][~active[0]], out["actual"][~active[0]]),
            "score changed on vetoed block",
        )
        if mode in control:
            key = control[mode]
            check(
                torch.equal(hidden[mode], hidden[key])
                and torch.equal(out[mode][..., 1], out[key][..., 1]),
                "alignment changed the copy-disabled readout",
            )
    return torch.stack([out[k] for k in MODES], 0).double()


def describe(documents, changed, count):
    """Mean document-level gains in nats per token. Positive favors the modification."""
    shape = (len(DOMAINS), N, len(MODES))
    check(
        documents.shape == shape
        and np.isfinite(documents).all()
        and not documents[..., 0].any(),
        "wrong full contrasts",
    )
    check(
        changed.shape == (len(DOMAINS), N)
        and changed.dtype.kind == "b"
        and not documents[~changed].any(),
        "unmasked collateral effect",
    )
    check(changed.sum() <= count <= 8 * changed.sum(), "wrong block coverage")
    directions = {
        "cue": [0, 1, 0, 0, 0],
        "order": [0, 0, 1, 0, 0],
        "joint": [0, 0, 0, 1, 0],
        "interaction": [0, -1, -1, 1, 0],
        "cue_over_reversed": [0, 1, 0, 0, -1],
    }
    z = documents @ np.asarray(list(directions.values())).T
    rng = np.random.default_rng(42)
    draws = np.zeros((DRAWS, z.shape[-1]))
    for domain in z:
        for start in range(0, DRAWS, 250):
            block = draws[start : start + 250]
            sampled = rng.integers(N, size=(len(block), N))
            block += domain[sampled].mean(axis=1) / len(DOMAINS)
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    total = len(DOMAINS) * N
    output = dict(
        documents=total,
        active_documents=int(changed.sum()),
        targets=total * 256,
        active_targets=count * 32,
        active_blocks=count,
        draws=DRAWS,
    )
    for i, name in enumerate(directions):
        data = z[..., i]
        output[name] = dict(
            gain=float(data.mean()),
            interval=intervals[:, i].tolist(),
            gain_on_active=float(data.sum() * 8 / count) if count else None,
            domain={
                label: float(np.mean(row))
                for label, row in zip(DOMAINS, data, strict=True)
            },
            better_documents=int((data > 0).sum()),
            worse_documents=int((data < 0).sum()),
            equal_documents=int((data == 0).sum()),
        )
    return output


@torch.inference_mode()
def evaluate(root, pilot, arm, expected):
    checkpoint, binding, docs, _ = verified(root, pilot, 2048, arm, expected)
    active = decisions(docs)
    m, identity = load(checkpoint, expected, 16384)
    check(identity == binding["identity"], "wrong checkpoint")
    variant = adaptive.view(m)
    changed = np.zeros(len(docs), dtype=bool)
    effects = np.zeros((len(docs), len(MODES)))
    count = 0
    diff = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for j, item in active.items():
            x = layout.dev._tensor(m, docs[j][None, :])
            loss = scores(m, variant, x, item)
            gain = loss[0, ..., 0] - loss[..., 0]
            check(gain.shape == (5, 8, 32), "different block shape")
            count += int(item[1].sum())
            changed[j] = True
            diff.append(digest(gain.tolist()))
            effects[j] = gain.mean((1, 2)).numpy()
    by_domain = (len(DOMAINS), N)
    here = Path(__file__).parent
    return dict(
        source=binding,
        split="development",
        coverage=COVERAGE,
        paired_gains=digest(diff),
        implementation=digest(
            [
                sha(here / p)
                for p in (
                    "natural.py",
                    "cue.py",
                    "reader.py",
                    "coverage.py",
                    "__init__.py",
                )
            ]
            + [
                sha(f)
                for d in (
                    Path(adaptive.__file__).parent,
                    Path(adaptive.__file__).parent.parent,
                    here.parent / "one_index",
                )
                for f in sorted(d.glob("*.py"))
            ]
        ),
        contrasts=describe(
            effects.reshape(*by_domain, -1), changed.reshape(*by_domain), count
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("F1", "F2"), required=True)
    parser.add_argument("--expected", required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
