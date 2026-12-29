"""Alternate implementation of the frozen choice and ID scoring on one training packet."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from chain_pointer import receipts
from bridge_probe import training as src
from chain_transfer import gated_training as driver, selector
from chain_transfer.training import inputs


ARTIFACT = "be74079759d4e17ccda08e6b5d0e5a400008e422d5b2e5af77db06faf1120a70"
REFERENCE = "4bbf93e8c3f9746412b95487467f762326005c525e30e4ef8c911bef6758b60b"


def read_weights(path):
    raw = Path(path).read_bytes()
    src._check(hashlib.sha256(raw).hexdigest() == ARTIFACT)
    saved = json.loads(raw)
    src._check(saved["reader"] == receipts.STATE and saved["sources"] == driver.code())
    return np.array(saved["coefficients"], dtype=np.float64)


def runs(a, b):
    """Extend all start pairs by length, independently of the ending-position DP."""
    equal = (a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)
    out = np.zeros((len(a), 5), dtype=np.int64)
    active = equal
    for length in range(1, 17):
        starts = active.any(axis=2)
        out[starts.any(axis=1), 4] = length
        if length <= 4:
            out[:, length - 1] = starts.sum(axis=1)
        if not starts.any():
            break
        active = active[:, :-1, :-1] & equal[:, length:, length:]
    return out


def independent_features(pair):
    a, b = pair.tokens.numpy().transpose(1, 0, 2)
    v = pair.visible.numpy()
    recent = pair.positions.numpy()[:, 0] > pair.positions.numpy()[:, 1]
    return np.column_stack((runs(v, a), runs(v, b), runs(a, b), recent))


def winners(address, ids):
    """Compress equal IDs into local bins and reduce in double precision."""
    v = np.asarray(address, dtype=np.float64)
    valid = ids >= 0
    if (not np.isfinite(v).all() or np.any(v < 0)
            or np.any(np.where(valid[:, None], 0., v) != 0)
            or np.any(v.sum(axis=-1) > 1.000002)):
        raise ValueError("invalid pointer mass")
    dense = np.zeros_like(v)
    first = (ids[:, :, None] == ids[:, None, :]).argmax(axis=-1)
    np.add.at(dense, (np.arange(len(ids))[:, None, None],
                      np.arange(v.shape[1])[None, :, None], first[:, None]), v)
    peak = dense.max(axis=-1)
    unique = (dense == peak[:, :, None]).sum(axis=-1) == 1
    index = dense.argmax(axis=-1)
    return np.where(unique & (peak > 1 - v.sum(axis=-1)),
                    np.take_along_axis(ids, index, axis=1), -1)


@torch.inference_mode()
def check_batch(rows, net, coef):
    pair = inputs(rows, "protected")
    x = independent_features(pair)
    solo = inputs(rows, "first")
    active = (x @ coef[1:] + coef[0] > 0) & (pair.positions[:, 1].numpy() >= 0)
    src._check(np.array_equal(x, selector.features(pair).numpy()))
    deployed, used = selector.apply(pair, torch.from_numpy(coef))
    src._check(np.array_equal(active, used.numpy()))
    ys = []
    for variant in (pair, solo):
        dist = net(variant)
        src._check(not dist.address[:, 4:].count_nonzero())
        ys.append(winners(dist.address[:, :4].numpy(), variant.tokens.flatten(1).numpy()))
    selected = np.where(active[:, None], *ys)
    src._check(np.array_equal(selected, net(deployed).top(deployed)[:, :4].numpy()))
    # Only now open the targets for scoring.
    for n, (_, truth, task, first_query, _) in enumerate(rows):
        gold = truth[truth >= 0]
        a, b, choice = (p[n, :len(gold)] for p in (*ys, selected))
        both, first, gated = (np.array_equal(x, gold) for x in (a, b, choice))
        measures = dict(
            queries=1, tokens=len(gold), use_pair=int(active[n]),
            both=int(both), first=int(first), gated=int(gated), either=int(first or both),
            gain_vs_both=int(gated and not both), loss_vs_both=int(both and not gated),
            gain_vs_first=int(gated and not first), loss_vs_first=int(first and not gated),
            correct_tokens=int((choice == gold).sum()), fallback_tokens=int((choice == -1).sum()),
        )
        yield task, first_query, measures


def replay(root, path, aggregate):
    src._check(torch.get_num_threads() == 1)
    payload = Path(aggregate).read_bytes()
    src._check(hashlib.sha256(payload).hexdigest() == REFERENCE)
    coef = read_weights(path)
    original = json.loads(payload)
    net = receipts.synthetic_reader()
    fields = src._empty()
    total = Counter()
    for rows in driver.packets(src._root(root), driver.EXTRA):
        for task, is_first, counts in check_batch(rows, net, coef):
            fields["all_queries"][task].update(counts)
            if is_first:
                fields["first_query"][task].update(counts)
            total.update(counts)
    src._check(json.loads(json.dumps(fields)) == original["training_only"]["additional"])
    src._check(receipts.fingerprint(net) == receipts.STATE)
    return dict(protocol="independent-address-reduction-v1", selector=ARTIFACT,
                reference=REFERENCE, split="training", cohort="additional",
                evaluator=driver.hash_file(__file__), task_and_first_query_totals_equal=True,
                generation=False, totals=total)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-root", required=True)
    cli.add_argument("--run", required=True, type=Path)
    args = cli.parse_args()
    value = replay(args.training_root, args.run / "private-selector.json", args.run / "aggregate.json")
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
