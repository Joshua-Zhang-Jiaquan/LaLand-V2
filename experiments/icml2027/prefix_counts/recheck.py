"""Second calculation on unaltered training suffixes.

Repeat the historical index and support, but replace the feature counter, mass
tilt, score reduction and resampling implementation. No new selector fit.
"""

from argparse import ArgumentParser
import math
import os
from pathlib import Path

import numpy as np
import torch

from copy_calibration import fit
from signature_gate import packets
from . import review, scalar
from .review import need


def near(a, b):
    need(abs(a - b) < 5e-12, "independent numerical reconstruction")


def measure(items, weights, chosen, theta, shuffle, rng):
    """Score from occurrence counts on the external positions. Pool by scalar ID."""
    total_active = []
    total_idle = []
    fallback = []
    for (ids, cut, locations), raw, retained in zip(items, weights, chosen, strict=True):
        # Independently count all visible positions except the three pages.
        ids = ids[: cut + 32]
        original = ids[:cut].reshape(-1, 16)
        remaining = np.ones(len(original), dtype=bool)
        remaining[-1] = False
        for p in locations:
            if p >= 0:
                remaining[int(p)] = False
        off = original[remaining].reshape(-1).astype(np.int64)
        cnt = np.bincount(off, minlength=248070)
        prior = [(int(cnt[y]) + 1 / 248070) / (len(off) + 1) for y in ids[cut : cut + 32]]
        raw_ids = list(dict.fromkeys(x for x in retained if x >= 0))
        values = [int(cnt[x]) for x in raw_ids]
        placebo = dict(zip(raw_ids, rng.permutation(values).tolist(), strict=True))
        active = [int(cnt[x]) if x >= 0 else 0 for x in retained]
        control = [int(placebo.get(x, 0)) for x in retained]
        sums = [[], [], []]
        for j, master in enumerate(raw):
            normal = max(1.0, math.fsum(master))
            gate = 1 - 0.5 * math.fsum(master) / normal
            for slot, tilted in zip(
                sums,
                (master, scalar.tilt(master, active, theta), scalar.tilt(master, control, shuffle)),
                strict=True,
            ):
                mass = math.fsum(
                    w for x, w in zip(retained, tilted, strict=True) if x == int(ids[cut + j])
                )
                slot.append(-math.log(gate * prior[j] + 0.5 * mass / normal))
        fallback.append(-math.fsum(math.log(x) for x in prior[:4]))
        total_active.append([math.fsum(row) for row in sums])
        total_idle.append(-math.fsum(math.log(x) for x in prior[4:]))
    return np.column_stack([fallback, total_active, total_idle])


def batch(reader, pairs):
    selected = fit.mix.collect([exposure for exposure, _ in pairs])
    support, _ = fit.mix.selector.apply(selected, reader.coef)
    raw = reader.reader(support).address[:, :4].double()
    return raw.tolist(), support.tokens.flatten(1).tolist()


def rows(root, reader, fixed):
    metadata, data = packets.load(root, "out", fit)
    rng = np.random.default_rng(25092)
    items = []
    pairs = []
    output = []
    for row, source in zip(metadata, data, strict=True):
        if row["task"] != "plain":
            continue
        ids = np.asarray(source)
        observed, other = fit.mix.language_pairs(ids)
        for j, (entry, control) in enumerate(zip(observed, other, strict=True)):
            items.append((ids, 16128 + j * 32, entry[2]))
            pairs.append((entry, control))
        if len(items) == 256:
            raw, retained = batch(reader, pairs)
            output.extend(measure(items, raw, retained, fixed["counts"], fixed["shuffle"], rng))
            if len(output) % 6144 == 0:
                print("reconstructed blocks", len(output), flush=True)
            items.clear()
            pairs.clear()
    need(len(output) == 24576 and not items, "ordinary blocks")
    return np.asarray(output).reshape(3072, 8, 5).sum(1)


def verify(data, reference):
    for j, key in enumerate(("fallback", "native", "counts", "shuffle")):
        scores = reference["scores"][key]
        near(scores["active"], math.fsum(data[:, j]) / 98304)
        near(scores["inactive"], math.fsum(data[:, 4]) / 688128)
        near(scores["all"], math.fsum(data[:, j] + data[:, 4]) / 786432)
    gaps = (data[:, 2, None] - data[:, [1, 3]]) / 256
    generator = np.random.default_rng(25094)
    all_draws = []
    for _ in range(200):
        indices = generator.integers(0, 3072, size=(50, 3072))
        mult = np.bincount(
            (indices + np.arange(50)[:, None] * 3072).ravel(), minlength=50 * 3072
        ).reshape(50, 3072)
        all_draws.append(mult @ gaps / 3072)
    ordered = np.sort(np.concatenate(all_draws), axis=0)
    for i, control in enumerate(("native", "shuffle")):
        report = reference["paired"][control]
        near(math.fsum(gaps[:, i]) / 3072, report["change"])
        for q, expected in zip((0.025, 0.975), report["interval95"], strict=True):
            a = (len(ordered) - 1) * q
            base = int(a)
            t = a - base
            near(expected, (1 - t) * ordered[base, i] + t * ordered[base + 1, i])


def main():
    arg = ArgumentParser(allow_abbrev=False)
    arg.add_argument("--data", required=True, type=Path)
    arg.add_argument("--selector", required=True, type=Path)
    args = arg.parse_args()
    need(
        __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized(),
        "CPU only",
    )
    d = review.load()
    review.check(d)
    root = fit.source._root(args.data)
    need(
        args.selector.is_absolute()
        and args.selector.resolve() == args.selector
        and fit.sha(args.selector) == d["source"]["selector"]
        and fit.digest(packets.identity(fit)) == d["source"]["previous"],
        "different support, training source or software",
    )
    reader = fit.mix.Frozen(args.selector)
    with torch.inference_mode(), torch.autocast("cpu", enabled=False):
        data = rows(root, reader, d["fit"]["fitted"])
    verify(data, d["ordinary"])
    print("verified four lexical scores and both paired intervals on 786432 training positions")


if __name__ == "__main__":
    main()
