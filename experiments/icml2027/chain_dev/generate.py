"""Frozen S17 with an auxiliary ID-only choice. No training data or held-out loader."""

import argparse
import os
from pathlib import Path

import torch

from data import PANEL, read, save, sha, check
from evaluation import development as dev, linked
from content_reader import panel
from chain_transfer import audit
from analysis_dev import conditional_cpu
from . import mix


class Reader:
    """Combine the selected address mass once per reveal on unchanged neural K/V."""

    def __init__(self, model, bank, address):
        self.model = model
        self.bank = bank
        self.address = address

    def __getattr__(self, key):
        return getattr(self.model, key)

    def score_slots(self, h, bank, selection, *, copy=True):
        check(bank is self.bank and copy and h.shape[:3] == (1, 1, 32), "changed neural read")
        base = self.model.score_slots(h, bank, selection)
        positions = torch.arange(32).view(1, 1, 32)[selection]
        check(positions.shape == base.shape[:-1] and positions.ndim == 1, "wrong slots")
        return augmented(base, self.address, positions)


def augmented(base, address, positions):
    check(address.value.shape == (1, mix.ACTIVE, 32) and address.ids.shape == (1, 32),
          "single query expected")
    valid = positions < mix.ACTIVE
    if not valid.any():
        return base
    check(positions.min() >= 0 and positions.max() < 32, "unknown slot")
    rows = base[valid].double().log_softmax(dim=-1)
    weights = address.value[0, positions[valid]]
    ids = address.ids.expand_as(weights)
    check((weights >= 0).all() and not weights[ids < 0].count_nonzero()
          and (weights.sum(-1) <= 1 + 1e-12).all(), "unsupported mass")
    sparse = torch.zeros_like(rows).scatter_add_(-1, ids.clamp_min(0), weights)
    keep = torch.log1p(-mix.BETA * weights.sum(-1, keepdim=True))
    updated = torch.logaddexp(rows + keep, (mix.BETA * sparse).log())
    check(torch.isfinite(updated).all(), "invalid generation probabilities")
    result = base.clone()
    result[valid] = torch.where(weights.sum(-1, keepdim=True) > 0,
                                updated.to(base.dtype), base[valid])
    return result


@torch.inference_mode()
def prepare(model, reader, state, prefix, index, seed):
    """The observer receives one strict prefix with no labels, task or query length."""
    tokens, lexical = mix.route(prefix, index, index.size * 16)
    mass, top, use = reader.address([tokens])
    prepared, route = linked._read(model, state, seed, "learned")
    check(list(lexical) == route["pages"] and index.size == state.keys.size(1),
          "lexical pair or prefix changed")
    paired = Reader(model, prepared[2], mass)
    return prepared, paired, top[0], int(use), int(lexical[1] != tokens[2][1])


def score(model, ready, seed, target, stale):
    prepared, paired, top, use, changed = ready
    check(3 <= len(target) <= 4, "development target width")
    native = linked._score(model, prepared, seed, target, stale)
    combined = linked._score(paired, prepared, seed, target, stale)
    return dict(native=native, mixed=combined, use_both=use, changed_companion=changed,
                addressed=int((top[:len(target)] == target).all()), tokens=len(target))


def document(model, reader, tokens, annotations, task, seed):
    state, cursor, rows = None, 0, []
    index = mix.ConditionalIndex()
    for j, ann in enumerate(annotations):
        cut, end = ann["answer"]
        check(cursor < cut < end and cut % 32 == 0, "noncausal answer")
        state = model.commit(dev._tensor(model, tokens[None, cursor:cut]), state)
        ready = prepare(model, reader, state, tokens[:cut], index, seed + j)
        cursor = cut
        old = ann["evidence"][0]
        stale = dev._tensor(model, tokens[old+8:old+12]) if task == "update" else None
        rows.append(score(model, ready, seed + j, dev._tensor(model, tokens[cut:end]), stale))
    return rows


def single(model, reader, doc, d, j):
    identity, prefixes, labels = panel.inputs(doc, d, j)
    seed, rows = 9000 + d * 20 + j, {}
    for name, prefix, label in zip(panel.CONDITIONS, prefixes, labels, strict=True):
        state = model.commit(dev._tensor(model, prefix[None]))
        ready = prepare(model, reader, state, prefix, mix.ConditionalIndex(), seed)
        stale = dev._tensor(model, labels[0]) if name == "latest" else None
        rows[name] = score(model, ready, seed, dev._tensor(model, label), stale)
    return dict(identity=identity, scores=rows)


def source():
    return dict(protocol="prefix-id-mixture-v1", native=conditional_cpu.source(),
                selector=audit.ARTIFACT, data=PANEL, bindings=linked.BINDINGS,
                observer=sha(Path(__file__)), mixture=sha(Path(mix.__file__)),
                layouts=sha(Path(panel.__file__)), beta=mix.BETA,
                device="CPU", split="development", exploratory=True)


def run(root, out, selector, checkpoint):
    check(torch.get_num_threads() == 1, "use a single CPU thread")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    code = source()
    reader = mix.Frozen(selector)
    model = conditional_cpu.load_cpu(checkpoint, root)
    print("verified reader and native model", flush=True)
    rows = {"linked": [], "single": []}
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for info, tokens, annotations in linked.documents(root, 0, 1):
            d = linked.LANGUAGES.index(info["domain"])
            seed = 210000 + d * 10000 + info["id"] * 100
            answers = document(model, reader, tokens, annotations, info["task"], seed)
            rows["linked"].append(dict(info, answers=answers))
            save(out / "private.json", rows)
            print("linked", len(rows["linked"]), flush=True)
        docs = dev.panel(root)
        for d in range(2):
            for j in range(20):
                rows["single"].append(single(model, reader, docs[d, j], d, j))
                save(out / "private.json", rows)
                print("single", len(rows["single"]), flush=True)
    check(code == source(), "evaluation source changed")
    save(out / "complete.json", dict(source=code, predictions=sha(out / "private.json")))
    print("complete", sha(out / "complete.json"), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "checkpoint", "selector"):
        cli.add_argument("--" + key, required=True, type=Path)
    a = cli.parse_args()
    run(a.data, a.out, a.selector, a.checkpoint)
