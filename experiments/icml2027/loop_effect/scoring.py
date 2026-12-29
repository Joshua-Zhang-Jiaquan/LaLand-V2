"""Score four plans with one frozen lexical read per boundary. CPU development only."""

import torch
from torch.nn import functional as F

from data import check
from context_dev import score as context
from evaluation import development as dev, linked
from . import view

LENGTHS = (4096, 16384)
DIAGNOSTICS = ("plan_rms", "project_rms", "first_rms", "second_rms")


def inputs(model, past, blocks, seed=None):
    offset = past.keys.size(1) * 16
    rot = model.rotation(blocks, offset)
    plans, bank, pair, rms = view.prepare(
        model, blocks, rot, past, seed=seed, read_only=seed is not None
    )
    shape = blocks.shape[:2]
    pos = torch.arange(shape[1]).view(1, -1, 1) * 2 + offset // 16
    check(
        tuple(plans) == view.ARMS
        and set(rms) == set(DIAGNOSTICS)
        and all(
            z.shape == shape
            and z.dtype == torch.float64
            and bool(torch.isfinite(z).all() and (z >= 0).all())
            for z in rms.values()
        )
        and len(bank) == 6
        and pair.shape == (*shape, 2)
        and bool(
            (pair >= 0).all() and (pair < pos - 1).all() and (pair[..., 0] != pair[..., 1]).all()
        ),
        "incomplete plans or noncausal retrieval",
    )
    return {k: (rot, p, bank) for k, p in plans.items()}, pair, rms


class FixedSuffix:
    """The ordinary scorer reads one already prepared prefix, never an alternate route."""

    def __init__(self, model, seq, past, prepared, pair):
        self.training = model.training
        self.cfg = model.cfg
        self.bos = model.bos
        self.denoise = model.denoise
        self.score_slots = model.score_slots
        self.seq, self.past, self.prepared, self.pair = seq, past, prepared, pair
        self.count = 0

    def commit(self, prefix):
        check(self.count == 0 and torch.equal(prefix, self.seq[:, :-256]), "wrong prefix")
        self.count = 1
        return self.past

    def rotation(self, blocks, offset):
        check(
            self.count == 1
            and offset == self.seq.shape[1] - 256
            and torch.equal(blocks, self.seq[:, -256:].reshape(2, 8, 32)),
            "wrong suffix",
        )
        self.count = 2
        return self.prepared[0]

    def prepare(self, blocks, rot, ck, training_labels, past):
        check(
            self.count == 2
            and not ck
            and not training_labels
            and past is self.past
            and rot is self.prepared[0]
            and torch.equal(blocks, self.seq[:, -256:].reshape(2, 8, 32)),
            "unexpected preparation",
        )
        self.count = 3
        return *self.prepared[1:], self.pair, None, None


def natural(model, seq, *, verify):
    check(
        seq.shape[0] == 2 and seq.shape[1] in LENGTHS and seq.dtype == torch.long, "unaligned text"
    )
    past = model.commit(seq[:, :-256])
    cells, pair, rms = inputs(model, past, seq[:, -256:].reshape(2, 8, 32))
    scores = {}
    for arm, parts in cells.items():
        frozen = FixedSuffix(model, seq, past, parts, pair)
        scores[arm] = dev.score_suffix(frozen, seq, suffix=256)
        check(frozen.count == 3, "unused preparation")
    if verify:
        check(scores["two"] == dev.score_suffix(model, seq, suffix=256), "native text mismatch")
    return [
        dict(
            loss={k: v[i]["nll"] * 256 for k, v in scores.items()},
            first={k: v[i]["first"] * 8 for k, v in scores.items()},
            rms={k: float(v[i].mean()) for k, v in rms.items()},
        )
        for i in (0, 1)
    ]


@torch.inference_mode()
def text(model, docs, d, j, n):
    check(docs.shape == (2, 16384) and 0 <= d < 4 and 0 <= j < 64 and j % 2 == 0, "text pairing")
    check(n in LENGTHS, "unknown text length")
    values = natural(model, dev._tensor(model, docs[:, -n:]), verify=j == 0)
    return [
        dict(domain=context.DOMAINS[d], index=j + i, **{str(n): cell})
        for i, cell in enumerate(values)
    ]


def forced(model, parts, target, predicted, first):
    # Greedy outputs are already complete for all four cells.
    observed = target.new_full((1, 1, 32), model.cfg.mask_id)
    logits = [first]
    for k in range(1, len(target)):
        observed[0, 0, k - 1] = target[k - 1]
        h, _, _ = model.denoise(observed, observed.new_full((1, 1), 4), *parts)
        logits.append(dev.slot_logits(model, h, parts[2], (slice(None), 0, k)))
    ce = F.cross_entropy(torch.cat(logits), target, reduction="none")
    check(bool(torch.isfinite(ce).all() and (ce >= 0).all()), "invalid causal loss")
    return (
        dict(
            loss=float(ce.double().sum()),
            first=int(first.argmax(-1) == target[0]),
            exact=int(torch.equal(predicted[: len(target)], target)),
        ),
        ce,
    )


def answer(model, past, seed, labels, *, verify):
    mask = torch.full((1, 1, 32), model.cfg.mask_id, dtype=torch.long)
    cells, pair, _ = inputs(model, past, mask, seed)
    generated = {arm: linked._predict(model, parts, seed) for arm, parts in cells.items()}
    target = dev._tensor(model, labels)
    n = len(target)
    check(
        target.shape == (n,)
        and n in (3, 4)
        and bool((target >= 0).all() and (target < model.cfg.text_vocab).all()),
        "invalid answer",
    )
    scores = {}
    for arm, parts in cells.items():
        selected, first, _ = generated[arm]
        scores[arm], ce = forced(model, parts, target, selected, first)
        if verify and arm == "two":
            # Run the unmodified reader a second time, solely for native validation.
            native, route = linked._read(model, past, seed, "learned")
            check(
                pair[0, 0].tolist() == route["pages"] and torch.equal(parts[1], native[1]),
                "trained plan or page changed",
            )
            direct = model.predict(past, seed=seed, generate=True)
            check(
                torch.equal(direct[1][0, :4], selected)
                and torch.equal(direct[0], first)
                and torch.equal(direct[2], pair[:, 0]),
                "native reveal mismatch",
            )
            score = linked._score(model, native, seed, target, None)
            check(
                score["exact"] == scores[arm]["exact"]
                and score["first"] == scores[arm]["first"]
                and score["first_nll"] == float(ce[0])
                and score["causal_nll"] == float(ce.mean()),
                "native causal score mismatch",
            )
    return dict(tokens=n, scores=scores)


@torch.inference_mode()
def document(model, info, tokens, annotations):
    d = linked.LANGUAGES.index(info["domain"])
    index = info["id"]
    seed = 210000 + d * 10000 + index * 100
    check(
        20 <= index < 36
        and info["task"] == linked.TASKS[(index - 20) % 4]
        and len(annotations) == 16,
        "linked roster",
    )
    past = None
    cursor = 0
    answers = []
    for i, ann in enumerate(annotations):
        start, end = ann["answer"]
        check(
            cursor < start < end <= len(tokens) and start % 32 == 0 and end - start in (3, 4),
            "incomplete clean block",
        )
        past = model.commit(dev._tensor(model, tokens[None, cursor:start]), past)
        cursor = start
        answers.append(
            answer(model, past, seed + i, tokens[start:end], verify=index == 20 and i == 0)
        )
    return dict(domain=info["domain"], index=index, task=info["task"], answers=answers)


@torch.inference_mode()
def single(model, doc, d, j):
    conditions, label, _ = context.probes(doc, d, j)
    seed = 9000 + d * 20 + j
    out = dict(domain=linked.LANGUAGES[d], index=j)
    for key, prompt in zip(("intact", "removed"), conditions, strict=True):
        prefix = dev._tensor(model, prompt[None])
        check(prefix.shape == (1, 16352) and label.shape == (4,), "wrong prompt length")
        past = model.commit(prefix, seeds=42)
        out[key] = answer(model, past, seed, label, verify=j == 0)
    return out
