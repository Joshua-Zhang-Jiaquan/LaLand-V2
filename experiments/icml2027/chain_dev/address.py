"""Retrieve once, compare address-only behavior without performing neural generation."""

from collections import Counter
import argparse
from pathlib import Path
import json
import torch
from data import PANEL, check, sha
from chain_transfer import audit
from content_reader import panel
from evaluation import development as dev, linked
from pair_pointer import receipts as alternative
from . import mix


def controls(reader, other, items):
    pair = mix.collect(items)
    first = mix.collect([
        (visible, tokens.copy(), position.copy()) for visible, tokens, position in items
    ])
    first.tokens[:, 1] = -1
    first.positions[:, 1] = -1
    _, gated, both = reader.address(items)
    out = dict(first=reader.reader(first).top(first)[:, :4],
               full=reader.reader(pair).top(pair)[:, :4], selected=gated,
               companion=other(pair).top(pair)[:, :4],
               no_rank=other(pair, no_rank=True).top(pair)[:, :4])
    check(torch.equal(gated, torch.where(both[:, None], out["full"], out["first"])),
          "selected address changed")
    return out, both


def reduce_batch(result, names, labels, totals):
    outputs, use = result
    check(use.shape == (len(names),) and len(labels) == len(names), "incomplete batch")
    for i, (tags, y) in enumerate(zip(names, labels, strict=True)):
        target = torch.as_tensor(y, dtype=torch.long)
        check(target.ndim == 1 and len(target) in (3, 4) and min(target) >= 0, "invalid answer")
        row = {k: int(torch.equal(v[i, :len(target)], target)) for k, v in outputs.items()}
        row.update(queries=1, use_both=int(use[i]))
        for tag in tags:
            totals.setdefault(tag, Counter()).update(row)


@torch.inference_mode()
def development(root, selector):
    check(torch.get_num_threads() == 1, "use a single CPU thread")
    reader, other = mix.Frozen(selector), alternative.frozen_reader()
    docs, totals = [], {}
    for meta, tokens, annotations in linked.documents(root, 0, 1):
        docs.append(meta)
        previous, ix = 0, mix.ConditionalIndex()
        items = []
        for ann in annotations:
            cut = ann["answer"][0]
            pair, _ = mix.route(tokens[:cut], ix, previous)
            items.append(pair)
            previous = cut
        result = controls(reader, other, items)
        targets = [tokens[slice(*a["answer"])] for a in annotations]
        tags = [["linked", "task-" + meta["task"], "linked-" + meta["domain"],
                 "first" if j == 0 else "later"] for j in range(len(targets))]
        reduce_batch(result, tags, targets, totals)
    check(len(docs) == 32 and linked._commitment(docs) == linked.BINDINGS, "input mismatch")
    corpus = dev.panel(root)
    for d in range(2):
        for j in range(20):
            _, prefixes, labels = panel.inputs(corpus[d, j], d, j)
            items = [mix.route(x, mix.ConditionalIndex())[0] for x in prefixes]
            result = controls(reader, other, items)
            tags = [[name, name + "-" + linked.LANGUAGES[d]] for name in panel.CONDITIONS]
            reduce_batch(result, tags, labels, totals)
    check(totals["linked"]["queries"] == 512
          and all(totals[k]["queries"] == 40 for k in panel.CONDITIONS), "answer counts")
    return dict(split="development", exploratory=True, generation=False,
                selector=audit.ARTIFACT, alternative=alternative.MODEL_SHA256,
                panel=PANEL, linked=linked.BINDINGS, reader=sha(Path(mix.__file__)),
                observer=sha(Path(__file__)), counts=totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--selector", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(development(args.data, args.selector), indent=2, sort_keys=True))
