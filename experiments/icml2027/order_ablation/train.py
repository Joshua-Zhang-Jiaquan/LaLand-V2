"""Omit one support-selection feature. Original training-only signals, examples and ridge."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from bridge_probe import training as src
from chain_pointer import receipts
from chain_transfer import audit, gated_training as gt, selector, training
from data import check

VERSION = "order-free-support-v1"


def fit_zero(features, both, first):
    x = features.clone()
    x[:, -1] = 0
    beta = selector.fit(x, both, first)
    check(len(beta) == 17 and beta[-1].item() == 0, "nonzero time coefficient")
    return beta


def fit(batches, net, expected):
    parts = []
    for rows in batches:
        pair = training.inputs(rows, "protected")
        first = training.inputs(rows, "first")
        features = selector.features(pair)
        y = torch.as_tensor(np.stack([row[1] for row in rows]))
        both_ok = gt.correct(gt.address(net, pair), y)
        first_ok = gt.correct(gt.address(net, first), y)
        parts.append((features, both_ok, first_ok))
    x, both, first = [torch.cat(chunk) for chunk in zip(*parts, strict=True)]
    check(len(x) == 16384 and int((both & ~first).sum()) == 4046
          and int((first & ~both).sum()) == 5581
          and torch.equal(selector.fit(x, both, first), expected), "different training packet")
    return fit_zero(x, both, first)


def independent(root, net, beta, trained):
    """Recheck all additional-packet reductions using NumPy start runs and pooled IDs."""
    fields = src._empty()
    for rows in gt.packets(root, gt.EXTRA):
        for task, initial, counts in audit.check_batch(rows, net, beta.numpy()):
            fields["all_queries"][task].update(counts)
            if initial:
                fields["first_query"][task].update(counts)
    check(json.loads(json.dumps(fields)) == trained, "independent reduction failed")


def run(folder, previous, dest):
    check(torch.get_num_threads() == 1, "one CPU thread required")
    root = src._root(folder)
    check(root not in (dest.resolve(), *dest.resolve().parents), "private output must be separate")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    expected = torch.from_numpy(audit.read_weights(previous))
    net = receipts.synthetic_reader()
    batch = list(gt.packets(root, src._RELEASES[0]))
    beta = fit(batch, net, expected)
    identity = dict(protocol=VERSION, ridge=selector.RIDGE, coefficient_omitted="relative_order",
                    reader=receipts.STATE, control=audit.ARTIFACT, sources=gt.code(),
                    packet=src._RELEASES[0][-1], trainer=gt.hash_file(__file__))
    model = dest / "private-order-free.json"
    gt.write(model, dict(identity, coefficients=beta.tolist()))
    frozen = gt.hash_file(model)
    print("frozen", frozen, flush=True)
    training_result = dict(screen=gt.evaluate(batch, net, beta))
    del batch
    for packet in (*src._RELEASES[1:], gt.EXTRA):
        training_result[packet[1]] = gt.evaluate(gt.packets(root, packet), net, beta)
        check(gt.hash_file(model) == frozen, "changed artifact")
        print("scored", packet[1], flush=True)
    independent(root, net, beta, training_result["additional"])
    check(receipts.fingerprint(net) == receipts.STATE and gt.hash_file(model) == frozen
          and beta.tolist() == json.loads(model.read_bytes())["coefficients"], "changed components")
    report = dict(identity, selector_sha256=frozen, split="training", generation=False,
                  exploratory=True, independent_additional=True,
                  verifier=gt.hash_file(audit.__file__), training_only=training_result)
    gt.write(dest / "aggregate.json", report)
    print("aggregate", gt.hash_file(dest / "aggregate.json"), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-root", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.training_root, args.reference, args.out)
