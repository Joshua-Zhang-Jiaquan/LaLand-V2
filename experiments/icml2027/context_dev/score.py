"""Matched natural suffixes and development-only constructed fresh-key probes."""

from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import evaluate as baseline
from data import check, PANEL, TOKENIZER, sha
from evaluation import controls, development as dev, inference, long_context as context
from evaluation.long_context import digest, is_hash
from . import depth


VERSION = "context-dev-16k-v1"
DOMAINS = baseline.DOMAINS
WIDTH = 16384
SUFFIX = 256
LOCAL = 4096
MODES = ("short", "full", "shuffled")
PAIRS = ("intact", "removed")
PANEL_PIN = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
TOKENIZER_PIN = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


def source_id():
    here = Path(__file__).parent
    files = {p.name: sha(p) for p in here.glob("*.py")}
    for mod in (baseline, controls, dev, inference, context):
        files[mod.__name__] = sha(Path(mod.__file__))
    return digest(files)


def permutation_seed(domain, i):
    return int(digest([VERSION, PANEL, "permutation", domain, i])[:8], 16)


def contexts(doc, domain, i):
    check(
        domain in DOMAINS
        and type(i) is int
        and 0 <= i < 64
        and doc.shape == (WIDTH,)
        and doc.dtype == np.dtype("<u4"),
        "natural development sample",
    )
    modes = context.context_controls(doc, permutation_seed(domain, i))
    check(
        tuple(modes) == MODES
        and all(np.array_equal(x[-LOCAL:], doc[-LOCAL:]) for x in modes.values()),
        "changed local text",
    )
    return modes


def _language(model, documents, domain, start, lengths):
    scorer = controls.score_suffix if hasattr(model.cfg, "family") else dev.score_suffix
    groups = [contexts(doc, domain, start + i) for i, doc in enumerate(documents)]
    results = []
    for i, x in enumerate(groups):
        target = x["full"][-SUFFIX:]
        results.append(
            dict(
                domain=domain,
                id=start + i,
                source=dev._digest(x["full"]),
                suffix=dev._digest(target),
                local=dev._digest(x["short"]),
                shuffled=dev._digest(x["shuffled"]),
                bytes=dev.byte_count(target, lengths),
                tokens=SUFFIX,
                scores={},
            )
        )
    for mode in MODES:
        batch = dev._tensor(model, np.stack([g[mode] for g in groups]))
        scores = scorer(model, batch, suffix=SUFFIX)
        for row, point in zip(results, scores, strict=True):
            row["scores"][mode] = {
                k: point[k] for k in ("nll", "first", "accuracy", "masked") if k in point
            }
    return results


def probes(doc, d, j):
    check(
        d in (0, 1)
        and type(j) is int
        and 0 <= j < 20
        and doc.shape == (WIDTH,)
        and doc.dtype == np.dtype("<u4"),
        "invalid probe source",
    )
    inputs, targets, p = baseline.probe(doc, WIDTH, j, 4200 + d * 100 + j)
    kept, removed = inputs[:2]
    answer = targets[0]
    check(
        np.array_equal(answer, targets[1])
        and np.array_equal(kept[p + 8 : p + 12], answer)
        and np.array_equal(kept[p : p + 8], kept[-8:])
        and np.array_equal(kept[:p], removed[:p])
        and np.array_equal(kept[p + 12 :], removed[p + 12 :])
        and np.array_equal(removed[:-8], doc[: WIDTH - 40])
        and not np.array_equal(kept, removed),
        "nonisolated evidence change",
    )
    return inputs[:2], answer, p


@torch.no_grad()
def answer(model, prompt, target, seed):
    # The original probe commits with default seed 42. Only the read uses the trial seed.
    ctx = inference.prefill(model, prompt, seeds=42)
    ctx = inference.Context(ctx.state, ctx.prefix, (seed,), ctx.length)
    first, tokens, _, _, _ = inference.read(model, ctx, generate=True)
    losses = inference.continuation_nll(model, ctx, target)
    check(
        losses.shape == (1, 4)
        and torch.allclose(
            losses[:, 0],
            F.cross_entropy(first, target[:, 0], reduction="none"),
            atol=1e-5,
            rtol=1e-5,
        ),
        "mismatched next-slot score",
    )
    return dict(
        first_nll=losses[0, 0].item(),
        answer_nll=losses.mean().item(),
        first=int(first.argmax(-1).item() == target[0, 0].item()),
        exact=int(torch.equal(tokens[:, :4], target)),
    )


def _probe(model, doc, d, j):
    inputs, target, p = probes(doc, d, j)
    result = dict(
        domain=DOMAINS[d],
        id=j,
        source=dev._digest(doc),
        prompt=dev._digest(inputs),
        target=dev._digest(target),
        position=p,
        gap=WIDTH - 52 - p,
        remote=p + 12 <= WIDTH - LOCAL,
        scores={},
    )
    for condition, x in zip(PAIRS, inputs, strict=True):
        result["scores"][condition] = answer(
            model, dev._tensor(model, x[None]), dev._tensor(model, target[None]), 9000 + d * 20 + j
        )
    return result


def _evaluate(model, panel, lengths, rank, world):
    language = []
    evidence = []
    for d, domain in enumerate(DOMAINS):
        for start in range(rank * 2, 64, world * 2):
            language.extend(
                _language(model, panel[d, start : start + 2, :WIDTH], domain, start, lengths)
            )
        if d < 2:
            for j in range(rank, 20, world):
                evidence.append(_probe(model, panel[d, j, :WIDTH], d, j))
    return dict(language=language, evidence=evidence)


def model_spec(model):
    c = model.cfg
    check(
        not model.training and c.decoder in ("ar", "diffusion") and c.max_seq >= WIDTH,
        "expected evaluation model",
    )
    return dict(
        config=digest(asdict(c)),
        family=getattr(c, "family", None),
        decoder=c.decoder,
        refinement=c.refinement,
        tied=getattr(c, "tied", None),
        rounds=getattr(c, "rounds", 1),
        location=getattr(c, "location", None),
        copy_dim=getattr(c, "copy_dim", 0),
    )


@torch.no_grad()
def evaluate(model, root, rank, world, *, checkpoint, extrapolate=False):
    """One rank on the immutable 16K development panel. CLI supplies a verified loaded model."""
    check(
        type(extrapolate) is bool
        and is_hash(checkpoint)
        and type(rank) is int
        and type(world) is int
        and 0 <= rank < world <= 8
        and PANEL_PIN == PANEL == baseline.PANEL
        and TOKENIZER_PIN == TOKENIZER,
        "invalid development protocol",
    )
    spec = model_spec(model)
    view = depth.Eight(model) if extrapolate else None
    panel = baseline.panel(root)
    check(
        panel.shape == (4, 64, 16896)
        and panel.dtype == np.dtype("<u4")
        and hashlib.sha256(panel).hexdigest() == PANEL_PIN,
        "wrong development panel",
    )
    lengths = dev.byte_lengths(root.parent / "hl-next16/raw/tokenizer.json")
    checks = dict(before=depth.fingerprint(model, view)) if extrapolate else None
    modes = dict(native=_evaluate(model, panel, lengths, rank, world))
    if extrapolate:
        modes["diagnostic_r8"] = _evaluate(view, panel, lengths, rank, world)
        checks["after"] = depth.fingerprint(model, view)
    depth.validate(checks, extrapolate)
    return dict(
        version=VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        source=source_id(),
        checkpoint=checkpoint,
        model=spec,
        world=world,
        rank=rank,
        extrapolate=extrapolate,
        checks=checks,
        modes=modes,
    )
