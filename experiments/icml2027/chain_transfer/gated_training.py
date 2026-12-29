"""Fit on one training packet, then score without any further fitting.

Fixed inputs only. This command does not open validation, confirmation or test.
"""

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
import os
from pathlib import Path

import torch
import numpy as np
from bridge_probe import training as src
from chain_pointer import reader, receipts
from chain_transfer import training as base, selector

EXTRA = (
    "part-02561", "additional",
    "cf26ea6ab57c7431e624e7e4ca19dc0e4215b2cb430d92b51feeed76b5423fc2",
)
VERSION = "prefix-selection-v1"


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code():
    return {
        name: hash_file(path)
        for name, path in (
            ("reader", reader.__file__), ("replica", receipts.__file__),
            ("baseline", base.__file__), ("selector", selector.__file__),
            ("driver", __file__), ("packets", src.__file__),
        )
    }


def packets(root, item):
    name, cohort, pin = item
    release = src._manifest(root, name, pin)
    path = root / name
    rows = json.loads(src._verified(path / "rows.json", release["rows"]))
    src._check(len(rows) == src._ROWS and Counter(r["task"] for r in rows) == release["tasks"])
    tags = None
    if cohort == "screen":
        content = src._verified(root.parent / "hl-next16/raw/links.jsonl", src._LINKS)
        tags = {r["slot"]: r for r in map(json.loads, content.splitlines())}
        src._check(len(content.splitlines()) == len(tags) == src._LINKED)
    data = src._tokens(path / "tokens.u32", release["tokens"])
    stream = base.queries(rows, data, tags)
    # The generator checks every prefix and support after verifying the packet.
    total = 0
    while batch := list(islice(stream, 256)):
        total += len(batch)
        yield batch
    src._check(total == src._QUERIES * src._LINKED)


def address(net, pair):
    with torch.inference_mode():
        top = net(pair).top(pair)
    src._check(top.shape == (len(pair.visible), 32))
    return top[:, :4].clone()


def correct(top, gold):
    valid = gold != -2
    return ((top == gold) | ~valid).all(dim=1)


def fit(root, net):
    parts, stored = [], []
    # No other training packets are opened during fitting.
    for rows in packets(root, src._RELEASES[0]):
        pair = base.inputs(rows, "protected")
        first = base.inputs(rows, "first")
        x = selector.features(pair)
        y, f = address(net, pair), address(net, first)
        labels = torch.as_tensor(np.stack([r[1] for r in rows]))
        parts.append((x, correct(y, labels), correct(f, labels)))
        stored.append(rows)
    x, y, f = [torch.cat(items) for items in zip(*parts, strict=True)]
    weights = selector.fit(x, y, f)
    return weights, dict(
        queries=len(x), pair_only=int((y & ~f).sum()), first_only=int((f & ~y).sum()),
        equal_outcome=int((f == y).sum()),
    ), stored


def commit(weights, design, directory):
    model = dict(
        protocol=VERSION, coefficients=weights.tolist(), reader=receipts.STATE, sources=code(),
        ridge=selector.RIDGE, packet=src._RELEASES[0][-1], fitting=design,
    )
    path = directory / "private-selector.json"
    write(path, model)
    stamp = hash_file(path)
    print("frozen selector", stamp, flush=True)
    return stamp


def count(batch, net, weights):
    pair = base.inputs(batch, "protected")
    masked, use = selector.apply(pair, weights)
    # Deployed branch dispatches exactly once, before measuring either control.
    target = address(net, masked)
    both = address(net, pair)
    first = address(net, base.inputs(batch, "first"))
    src._check(torch.equal(target, torch.where(use[:, None], both, first)))
    gold = torch.as_tensor(np.stack([row[1] for row in batch]))
    paired, solo, result = [correct(value, gold) for value in (both, first, target)]
    expected = (gold != -2)
    return {
        "use_pair": use.long(), "both": paired.long(), "first": solo.long(),
        "either": (paired | solo).long(), "gated": result.long(),
        "gain_vs_both": (result & ~paired).long(), "loss_vs_both": (~result & paired).long(),
        "gain_vs_first": (result & ~solo).long(), "loss_vs_first": (~result & solo).long(),
        "tokens": expected.sum(1), "correct_tokens": ((target == gold) & expected).sum(1),
        "fallback_tokens": ((target < 0) & expected).sum(1),
    }


def evaluate(batches, net, weights):
    out = src._empty()
    for batch in batches:
        groups = count(batch, net, weights)
        for scope in ("all_queries", "first_query"):
            for task in src._TASKS:
                mask = torch.tensor([
                    r[2] == task and (scope == "all_queries" or r[3]) for r in batch
                ])
                if mask.any():
                    data = {k: int(v[mask].sum()) for k, v in groups.items()}
                    data["queries"] = int(mask.sum())
                    out[scope][task].update(data)
    return out


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def run(folder, destination):
    src._check(torch.get_num_threads() == 1)
    root = src._root(folder)
    dest = Path(destination)
    src._check(root not in dest.resolve().parents)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    net = receipts.synthetic_reader()
    weights, design, train = fit(root, net)
    stamp = commit(weights, design, dest)
    evaluated = {"screen": evaluate(train, net, weights)}
    del train
    for item in (*src._RELEASES[1:], EXTRA):
        _, cohort, _ = item
        evaluated[cohort] = evaluate(packets(root, item), net, weights)
        src._check(stamp == hash_file(dest / "private-selector.json"))
        print("verified", cohort, flush=True)
    src._check(receipts.fingerprint(net) == receipts.STATE)
    src._check(weights.tolist() == json.loads((dest / "private-selector.json").read_bytes())["coefficients"])
    public = dict(
        split="training", protocol=VERSION, exploratory=True, generation=False,
        sources=code(), fitted="screen", judgment="address-only", fitting=design,
        components=dict(reader=1030, selector=len(weights)), penalty=selector.RIDGE,
        selector_sha256=stamp, frozen_reader=receipts.STATE, additional_manifest=EXTRA[-1],
        training_only=evaluated,
    )
    write(dest / "aggregate.json", public)
    print("aggregate", hash_file(dest / "aggregate.json"), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-root", required=True)
    cli.add_argument("--out", required=True)
    a = cli.parse_args()
    run(a.training_root, a.out)
