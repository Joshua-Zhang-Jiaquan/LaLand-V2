"""Measure real causal language cost against the same adaptive address policy."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from adaptive_postings.unigram import reader as adaptive
from cycle_four import layout
from data import check, sha
from distant_sums.reader import load
from evaluation.long_context import digest
from relay_alignment import natural as control, reader
from remote_cues.__main__ import verified
from remote_cues.summary import N, DOMAINS, DRAWS

from . import losses, decode

PINS = {
    "F2": "e8dc7bbe5352e2667e9da7a0554fc9e82f05447f12d0445406b255b643b02c02",
    "F1": "fb97fca61bb80a10f94ed2453a5c8993b154bbf121561b0cb14423b5f63bd3cb",
}
CONTRASTS = (
    "hard_minus_actual",
    "posterior_minus_actual",
    "fixed_minus_actual",
    "posterior_minus_fixed",
    "posterior_minus_hard",
)


def contrast(total, x, active):
    left, right = x.unbind(-1)
    fixed = losses(x, fixed=True)
    causal = losses(x)
    check(
        torch.equal(left[~active], right[~active])
        and torch.equal(fixed[..., 0], causal[..., 0]),
        "veto or initial prior mismatch",
    )
    drift = abs(total[active] - causal[active].sum(-1)).double()
    check(
        torch.isfinite(x).all() and (drift <= 0.0001).all(), "posterior update mismatch"
    )
    regret = causal.double().sum(-1) - x.double().sum(-2).amin(-1)
    check((regret[active] <= math.log(2) + 0.0001).all(), "per-block bound violation")
    # Compute the published token effects with the production float32
    # posterior and a double-precision reduction. Inactive blocks retain A exactly.
    observed = torch.stack(
        [right - left, causal - left, fixed - left, causal - fixed, causal - right],
        dim=-1,
    )
    effects = observed.masked_fill(~active[..., None, None], 0.0).double()
    return effects, float(drift.max()), float(regret[active].max())


def report(values, count):
    check(
        values.shape == (len(DOMAINS), N, len(CONTRASTS))
        and np.isfinite(values).all()
        and 0 < count <= len(DOMAINS) * N * 8,
        "unregistered contrasts",
    )
    rng = np.random.default_rng(42)
    draws = np.zeros((DRAWS, len(CONTRASTS)))
    for d in values:
        for start in range(0, DRAWS, 250):
            subset = draws[start : start + 250]
            sample = rng.integers(N, size=(len(subset), N))
            subset += d[sample].mean(1) / len(DOMAINS)
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    result = {}
    for i, name in enumerate(CONTRASTS):
        d = values[..., i]
        result[name] = dict(
            delta=float(d.mean()),
            interval=ci[:, i].tolist(),
            active_delta=float(d.sum() * 8 / count),
            domains={k: float(t.mean()) for k, t in zip(DOMAINS, d, strict=True)},
            lower=int((d < 0).sum()),
            higher=int((d > 0).sum()),
            unchanged=int((d == 0).sum()),
        )
    return result


def parent_code():
    here = Path(control.__file__).parent
    return digest(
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
    )


def code():
    here = Path(__file__).parent
    return digest(
        [
            sha(here / n)
            for n in ("__init__.py", "heads.py", "decode.py", "natural.py", "DESIGN.md")
        ]
        + [sha(reader.__file__), sha(control.__file__), parent_code()]
    )


@torch.inference_mode()
def measure(root, pilot, arm, expected):
    source = (
        Path(control.__file__).parent / "evidence" / (arm.lower() + "-language.json")
    )
    check(sha(source) == PINS[arm], "hard intervention changed")
    old = json.loads(source.read_text())
    check(old["implementation"] == parent_code(), "changed hard cue dependencies")
    path, binding, docs, _ = verified(root, pilot, 2048, arm, expected)
    check(binding == old["source"], "different model or development panel")
    cases = control.decisions(docs)
    m, identity = load(path, expected, 16384)
    check(identity == binding["identity"], "wrong checkpoint")
    variant = adaptive.view(m)
    values = np.zeros((len(docs), len(CONTRASTS)))
    count = 0
    diffs = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for j, (pair, active, cue) in cases.items():
            x = layout.dev._tensor(m, docs[j][None, :])
            state = m.commit(x[:, :-256])
            labels = x[:, -256:].view(1, 8, 32)
            rot = m.rotation(labels, 16128)
            plan, bank, selected, _, _ = variant.prepare(
                labels, rot, False, False, state
            )
            predicted, match = reader.propose(bank)
            check(
                torch.equal(pair, selected)
                and torch.equal(active, predicted)
                and torch.equal(cue, match),
                "changed decision",
            )
            total, terms, applied = decode.observe(m, (rot, plan, bank), labels)
            check(torch.equal(active, applied), "gate changed")
            z, drift, regret = contrast(total, terms, active)
            values[j] = z[0].mean((0, 1)).tolist()
            count += int(active.sum())
            diffs.append([digest(z.tolist()), drift, regret])
    output = report(values.reshape(len(DOMAINS), N, -1), count)
    previous = old["contrasts"]["cue"]
    check(
        count == old["contrasts"]["active_blocks"]
        and len(cases) == old["contrasts"]["active_documents"],
        "different population",
    )
    actual = output["hard_minus_actual"]
    check(
        abs(previous["gain"] + actual["delta"]) <= 1.0e-7
        and previous["worse_documents"] == actual["higher"]
        and previous["better_documents"] == actual["lower"]
        and previous["equal_documents"] == actual["unchanged"]
        and all(
            abs(a + b) <= 1.0e-7
            for a, b in zip(previous["interval"], actual["interval"][::-1], strict=True)
        )
        and all(
            abs(previous["domain"][name] + actual["domains"][name]) <= 1.0e-7
            for name in DOMAINS
        ),
        "control NLL changed",
    )
    return dict(
        binding=binding,
        implementation=code(),
        prior=PINS[arm],
        split="development",
        targets=len(docs) * 256,
        documents=len(docs),
        active_documents=len(cases),
        active_blocks=count,
        draws=DRAWS,
        bound=count * math.log(2) / (len(docs) * 256),
        maximum_block_residual=max(z[1] for z in diffs),
        maximum_regret=max(z[2] for z in diffs),
        contrasts=output,
        receipt=digest(diffs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pilot"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--arm", required=True, choices=tuple(PINS))
    torch.set_num_threads(1)
    print(
        json.dumps(
            measure(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
