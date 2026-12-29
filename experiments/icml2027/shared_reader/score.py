"""Post-generation evaluation wrappers. No data or checkpoint loader."""

import torch
from torch.nn import functional as F

from chain_dev import generate, language as baseline
from content_reader import panel
from data import check
from evaluation import development as dev

from .reader import Stream


@torch.inference_mode()
def score(ready, target, stale=None):
    pred = ready.generate()
    n = len(target)
    check(n in (3, 4) and (stale is None or stale.shape == (4,)), "unsupported answer")
    results = {}
    y = torch.full((1, 1, 32), ready.model.cfg.mask_id, dtype=torch.long)
    logits = {k: [r.first] for k, r in pred.items()}
    for k in range(1, n):
        y[0, 0, k - 1] = target[k - 1]
        h, _, _ = ready.model.denoise(y, y.new_full((1, 1), 4), *ready.prepared)
        base = dev.slot_logits(ready.model, h, ready.prepared[2], (slice(None), 0, k))
        logits["native"].append(base)
        logits["mixed"].append(generate.augmented(base, ready.mass, torch.tensor([k])))
    for name, r in pred.items():
        losses = F.cross_entropy(torch.cat(logits[name]), target, reduction="none")
        results[name] = dict(
            first=int(r.first.argmax(-1) == target[0]),
            exact=int((r.tokens[:n] == target).all()),
            first_nll=float(losses[0]),
            causal_nll=float(losses.mean()),
            masked_nll=float(F.cross_entropy(r.masked[:n], target)),
        )
        if stale is not None:
            results[name]["stale"] = int((r.tokens[:4] == stale).all())
    return dict(
        **results,
        tokens=n,
        changed_companion=int(ready.changed.item()),
        use_both=int(ready.use.item()),
        addressed=int((ready.top[0, 0, :n] == target).all()),
        pair=ready.pair[0, 0].tolist(),
        work=ready.work[0],
    )


@torch.inference_mode()
def document(model, reader, tokens, annotations, task, seed, *, route):
    stream = Stream(model, reader, route)
    cursor = 0
    rows = []
    for j, ann in enumerate(annotations):
        cut, end = ann["answer"]
        check(
            cursor < cut < end <= len(tokens) and cut % 32 == 0 and 3 <= end - cut <= 4,
            "noncausal document",
        )
        stream.commit(dev._tensor(model, tokens[None, cursor:cut]))
        ready = stream.prepare(seed + j)
        cursor = cut
        stale = None
        if task == "update":
            old = ann["evidence"][0]
            stale = dev._tensor(model, tokens[old + 8 : old + 12])
        rows.append(score(ready, dev._tensor(model, tokens[cut:end]), stale))
        del ready
    return rows


@torch.inference_mode()
def single(model, reader, doc, d, j, *, route, n=16384):
    identity, prefixes, labels = panel.inputs(doc, d, j, n=n)
    seed = 9000 + d * 20 + j
    scores = {}
    for name, prefix, label in zip(panel.CONDITIONS, prefixes, labels, strict=True):
        stream = Stream(model, reader, route)
        stream.commit(dev._tensor(model, prefix[None]))
        ready = stream.prepare(seed)
        stale = dev._tensor(model, labels[0]) if name == "latest" else None
        scores[name] = score(ready, dev._tensor(model, label), stale)
        del ready, stream
    return dict(identity=identity, scores=scores)


@torch.inference_mode()
def language(model, reader, docs, cap, *, route, suffix=256):
    check(
        docs.ndim == 2 and 64 + suffix <= cap <= docs.shape[1] and cap % 32 == suffix % 32 == 0,
        "unaligned development extent",
    )
    rows = docs[:, -cap:]
    seq = torch.tensor(rows.astype("int64"))
    stream = Stream(model, reader, route)
    stream.commit(seq[:, :-suffix])
    ready = stream.prepare_suffix(seq[:, -suffix:])
    gold = seq[:, -suffix:].reshape(len(seq), -1, 32)
    base, mixed = ready.causal(gold)
    values = baseline.contributions(
        ready.mass,
        gold[:, :, :4].flatten(0, 1),
        base[:, :, :4].flatten(0, 1),
        ready.top.flatten(0, 1),
    )
    return [
        dict(
            fingerprint=dev._digest(doc),
            suffix=dev._digest(doc[-suffix:]),
            use_both=int(ready.use[i].sum()),
            changed_companion=int(ready.changed[i].sum()),
            pairs=ready.pair[i].tolist(),
            work=ready.work[i],
            native_nll=float(base[i].sum()),
            mixed_nll=float(mixed[i].sum()),
            inactive_nll=float(base[i, :, 4:].sum()),
            **{k: v.reshape(len(rows), -1)[i].sum().item() for k, v in values.items()},
        )
        for i, doc in enumerate(rows)
    ]
