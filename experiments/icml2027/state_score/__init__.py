"""Matched state-loop development scores. No change to model definitions or position handling."""

import numpy as np
import torch

from data import check
from evaluation import development as dev
from state_intervention import MODES, prepare
from state_loop import layout
from state_loop.model import gaussian

from .checkpoint import load

POLICIES = ("native", "anchored", "document")
HEADS = ("live", "head_off")
N = 4 * 58


def matched_seeds(full_seeds, omitted, latent_width):
    """Shift only the row RNG counter by the number of omitted latent coordinates."""
    modulus = 1 << 32
    check(
        type(omitted) is int
        and omitted >= 0
        and omitted % 32 == 0
        and type(latent_width) is int
        and latent_width > 0
        and len(full_seeds) > 0
        and all(type(s) is int and 0 <= s < modulus for s in full_seeds),
        "invalid Gaussian coordinates",
    )
    shift = omitted * latent_width * pow(0x1E35A7BD, -1, modulus)
    return [(seed + shift) % modulus for seed in full_seeds]


def _seeds(model, rows, short, full, suffix):
    d = model.refiner.project.out_features
    probe = model.bos.new_empty((len(rows), suffix // 32, 32, d))
    doc = [43 + i for i in rows]
    aligned = [[42] * len(rows), doc]
    cropped = [matched_seeds(x, full - short, d) for x in aligned]
    for a, b in zip(aligned, cropped, strict=True):
        check(
            torch.equal(
                gaussian(probe, a, (full - suffix) // 32),
                gaussian(probe, b, (short - suffix) // 32),
            ),
            "latent draws differ across widths",
        )
    return ((None, *cropped), (None, None, doc))


def _crop(model, seq, suffix, assignments, modes):
    start = seq.size(1) - suffix
    past = model.commit(seq[:, :start])
    x = seq[:, start:].reshape(len(seq), -1, 32)
    rot = model.rotation(x, start)
    reference = None
    outputs = []
    for seeds in assignments:
        # The anchored 16K arm is literally the original forward pass.
        if seeds is None and outputs:
            outputs.append(outputs[0])
            continue
        paths = []
        for mode in modes:
            plan, bank, pages = prepare(model, x, rot, mode=mode, past=past, seeds=seeds)[:3]
            evidence = (pages, *bank[:5], *bank[5])
            if reference is None:
                reference = evidence
            check(
                all(torch.equal(a, b) for a, b in zip(reference, evidence, strict=True)),
                "intervention changed the prefix read",
            )
            h, _, mass = model.denoise(x, x.new_ones(x.shape[:2]), rot, plan, bank)
            check(torch.isfinite(mass).all(), "nonfinite background")
            heads = torch.stack(
                [
                    dev._block_scores(model, h, x, bank, copy=on)[0].reshape(len(seq), suffix)
                    for on in (True, False)
                ],
                1,
            )
            if model.cfg.rounds == 1 and paths:
                check(torch.equal(heads, paths[0]), "one-step control changed scores")
            paths.append(heads)
        outputs.append(torch.stack(paths, 2))
        if model.cfg.dynamics == "residual":
            check(torch.equal(outputs[-1], outputs[0]), "deterministic arm changed with seed")
    return torch.stack(outputs, 1)


@torch.inference_mode()
def paired(model, seq, rows, *, short=4096, suffix=256, feedback=False):
    """CPU token NLL by row, crop, noise policy, pointer, intervention and slot."""
    check(
        type(feedback) is bool
        and type(short) is int
        and type(suffix) is int
        and seq.ndim == 2
        and seq.device.type == model.bos.device.type == "cpu"
        and seq.dtype == torch.long
        and 0 < len(rows) == len(seq)
        and len(set(rows)) == len(rows)
        and all(type(i) is int and 0 <= i < N for i in rows)
        and 32 <= suffix < short < seq.size(1) <= model.cfg.max_seq
        and suffix % 32 == short % 32 == seq.size(1) % 32 == 0
        and (seq >= 0).all()
        and (seq < model.cfg.text_vocab).all(),
        "invalid paired language request",
    )
    modes = MODES if feedback else ("native",)
    assignments = _seeds(model, rows, short, seq.size(1), suffix)
    result = torch.stack(
        [
            _crop(model, crop, suffix, seeds, modes)
            for crop, seeds in zip((seq[:, -short:], seq), assignments, strict=True)
        ],
        1,
    )
    check(torch.isfinite(result).all() and (result >= 0).all(), "invalid NLL")
    return result


def _documents(root):
    """Bind the exact in-memory rows used for inference before scoring any row."""
    docs, lengths = layout._documents(root), layout._lengths(root)
    selected, _ = layout._select(docs, lengths)
    check(layout.COUNT == 58 and len(selected) == 4, "changed domain count")
    labels, windows = [], []
    for d, domain in enumerate(dev.DOMAINS):
        check(len(selected[d]) == 58, "changed document count")
        for i, index in enumerate(selected[d]):
            doc = docs[d, index]
            suffix = doc[-256:]
            labels.append(
                dict(
                    domain=domain,
                    id=i,
                    span=16384,
                    source=dev._digest(doc),
                    suffix=dev._digest(suffix),
                    tokens=256,
                    bytes=dev.byte_count(suffix, lengths),
                )
            )
            windows.append(doc)
    check(layout._inventory(labels, [], False) == layout.SUFFIXES, "development binding")
    return np.stack(windows)


def evaluate(model, root, *, feedback=False):
    from .stats import summarize

    windows = _documents(root)
    check(windows.shape == (N, 16384), "wrong evaluation geometry")
    batches = []
    with torch.autocast("cpu", enabled=False):
        for i in range(0, N, 2):
            seq = torch.from_numpy(windows[i : i + 2].astype(np.int64))
            batches.append(paired(model, seq, [i, i + 1], feedback=feedback).numpy())
    return summarize(np.concatenate(batches))
