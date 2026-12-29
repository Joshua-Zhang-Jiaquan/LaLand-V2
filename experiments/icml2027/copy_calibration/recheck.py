"""Fixed-decision training audit with independent overlap, integer and ID reduction paths."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path

import numpy as np
import torch

from chain_dev import mix
from chain_transfer import audit
from data import check, sha
from . import fit, review


def score(x, top, w):
    """Python integers. None denotes an incomplete proposal, including unscored slots."""
    check(x.shape == (len(top), 16) and top.shape == (len(x), 4) and len(w) == 17, "wrong inputs")
    return [
        (
            w[0] + sum(int(a) * b for a, b in zip(features, w[1:], strict=True))
            if min(ids) >= 0
            else None
        )
        for features, ids in zip(x, top.tolist(), strict=True)
    ]


def replay_top(address, ids):
    """Same FP32 reduction. Keep one lane per ID before selecting the best two."""
    same = ids[:, :, None] == ids[:, None, :]
    first = (ids >= 0) & ~torch.tril(same, diagonal=-1).any(dim=-1)
    mass = torch.bmm(address, same.to(address.dtype))
    peak, which = mass.masked_fill(~first[:, None], -torch.inf).topk(2, dim=2)
    valid = (peak[:, :, 0] > peak[:, :, 1]) & (peak[:, :, 0] > (1 - address.sum(-1)).clamp_min(0))
    return torch.where(valid, ids.gather(1, which[:, :, 0]), -1)[:, :4].numpy()


def rounding_gap(row, ids, native, other):
    """How far behind the best choice could the FP32 result be under high precision?"""
    scores = {
        i: math.fsum(float(x) for x, j in zip(row, ids, strict=True) if j == i)
        for i in set(ids)
        if i >= 0
    }
    scores[-1] = max(0.0, 1 - math.fsum(row))
    peak = sorted(scores.values(), reverse=True)
    high = peak[0]
    check(other in scores and native in scores and len(peak) > 1, "unexpected ID")

    # Abstention in the presence of a tie costs the gap to the runner-up.
    def deficit(choice):
        return high - (max(scores[-1], peak[1]) if choice == -1 else scores[choice])

    check(deficit(other) <= 1.0e-12, "reference mass mismatch")
    gap = deficit(native)
    # 32-term nonnegative sums and one subtraction. Record the actual maximum as well.
    check(gap <= 2 * 33 * np.finfo(np.float32).eps, "disagreement exceeds FP32 summation error")
    return gap


def reduce(pair, posterior, x, w, threshold, stats):
    ids = pair.tokens.flatten(1)
    native = replay_top(posterior.address, ids)
    check(np.array_equal(native, posterior.top(pair)[:, :4].numpy()), "FP32 winner replay mismatch")
    other = audit.winners(posterior.address[:, :4].numpy(), ids.numpy())
    original = score(x, native, w)
    alternate = score(x, other, w)
    mismatch = other != native
    changed = 0
    incomplete = 0
    for a, b in zip(original, alternate, strict=True):
        changed += int((a is not None and a > threshold) != (b is not None and b > threshold))
        incomplete += int((a is None) != (b is None))
    for i, j in zip(*np.nonzero(mismatch), strict=True):
        gap = rounding_gap(
            posterior.address[i, j].tolist(), ids[i].tolist(), int(native[i, j]), int(other[i, j])
        )
        stats["max_deficit"] = max(stats.get("max_deficit", 0.0), gap)
    stats.update(
        slots=int(native.size),
        changed_slots=int(mismatch.sum()),
        changed_proposals=int(mismatch.any(axis=1).sum()),
        changed_completeness=incomplete,
        changed_gate=changed,
        changed_accepted_ids=sum(
            int(flag and a is not None and a > threshold)
            for flag, a in zip(mismatch.any(axis=1), original, strict=True)
        ),
    )
    return native, original, alternate


def observe(items, frozen, w, threshold, stats):
    unmasked = mix.collect(items)
    x = audit.independent_features(unmasked)
    coeff = frozen.coef.numpy()
    use = (x @ coeff[1:] + coeff[0] > 0) & (unmasked.positions[:, 1].numpy() >= 0)
    include = torch.as_tensor(np.column_stack([np.ones(len(use), dtype=bool), use]))
    pair = mix.Pair(
        unmasked.visible,
        torch.where(include[:, :, None], unmasked.tokens, -1),
        torch.where(include, unmasked.positions, -1),
    )
    posterior = frozen.reader(pair)
    return reduce(pair, posterior, x, w, threshold, stats)


def document_maxima(scores):
    check(len(scores) == 3072 * 16, "incomplete score inventory")
    return [
        max((v for v in scores[j : j + 16] if v is not None), default=-1)
        for j in range(0, len(scores), 16)
    ]


def summarize(scores, cutoff):
    docs = document_maxima(scores)
    by_length = {}
    for first, n in ((0, "4096"), (8, "16384")):
        windows = [scores[j : j + 8] for j in range(first, len(scores), 16)]
        activated = [sum(v is not None and v > cutoff for v in row) for row in windows]
        by_length[n] = dict(
            blocks=8 * len(windows),
            active_blocks=sum(activated),
            active_documents=sum(k > 0 for k in activated),
            complete=sum(v is not None for row in windows for v in row),
        )
    return dict(
        documents=len(docs), active_documents=sum(k > cutoff for k in docs), by_length=by_length
    )


def fixed_check(root, frozen, gate, report):
    threshold = gate["threshold"]
    weights = gate["weights"]
    observed = Counter()
    precision = {k: Counter(max_deficit=0.0) for k in ("calibration", "natural", "linked")}
    for key, packet in (("calibration", fit.CAL), ("natural", fit.OUT)):
        values = []
        alternative = []
        for items in fit.plain(root, packet, fit.LENGTHS):
            _, z, alt = observe(items, frozen, weights, threshold, precision[key])
            alternative.extend(alt)
            values.extend(z)
        if key == "calibration":
            order = sorted(document_maxima(values), reverse=True)
            check(max(0, order[2]) == threshold, "unexpected threshold")
            stable = max(0, sorted(document_maxima(alternative), reverse=True)[2]) == threshold
        check(summarize(values, threshold) == report[key], "different document decisions")
        observed[key] = len(values)
    tasks = {k: Counter() for k in fit.source._TASKS}
    detail = Counter()
    for rows in fit.prior.packets(root, fit.OUT):
        top, z, _ = observe(
            [item[0]["protected"] for item in rows], frozen, weights, threshold, precision["linked"]
        )
        for ids, s, (_, target, task, *_) in zip(top, z, rows, strict=True):
            valid = target >= 0
            check(bool(valid.any()) and np.all(target[~valid] == -2), "invalid padding")
            correct = np.array_equal(ids[valid], target[valid])
            complete = s is not None
            accept = complete and s > threshold
            tasks[task].update(
                requests=1,
                complete=int(complete),
                correct=int(correct),
                accepted=int(accept),
                accepted_correct=int(accept and correct),
            )
            detail.update(
                eligible_correct=int(complete and correct),
                incomplete_correct=int(not complete and correct),
                eligible_tied=int(complete and s == threshold),
                eligible_below=int(complete and s < threshold),
                eligible_above=int(accept),
            )
    check(fit.digest(tasks) == fit.digest(report["linked"]), "different linked results")
    return dict(
        ordinary_blocks=observed,
        linked_queries=sum(x["requests"] for x in tasks.values()),
        linked=detail,
        fp64_reduction=precision,
        fp64_same_calibration_rank_value=stable,
        matched_threshold=True,
        matched_counts=True,
    )


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("data", "selector", "first", "repeat", "training", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--training-sha256", required=True)
    args = cli.parse_args()
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not args.out.resolve().is_relative_to(args.data.resolve()),
        "private CPU check",
    )
    root = fit.source._root(args.data)
    report = review.pinned(args.training, args.training_sha256)
    gate = review.models(args.first, args.repeat, report["gate"])
    check(
        report["split"] == "training"
        and report["provenance"] == fit.identity()
        and all(report[k] == gate[k] for k in ("fit", "calibration")),
        "different calibration",
    )

    def version():
        return fit.digest([sha(Path(__file__)), sha(Path(review.__file__))])

    pin = version()
    with torch.inference_mode():
        result = fixed_check(root, mix.Frozen(args.selector), gate, report)
    check(version() == pin and report["provenance"] == fit.identity(), "code drift")
    print(
        "recheck",
        fit.exclusive(
            args.out, dict(split="training", review=pin, training=args.training_sha256, **result)
        ),
    )


if __name__ == "__main__":
    main()
