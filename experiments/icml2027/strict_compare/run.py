"""Replay the stricter posting rule using only complete, pinned F2 archives."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import log
from pathlib import Path

import numpy as np
import torch

from cache_131 import engine as c
from donor_65.members import require, sha
from dual_history import run as dual
from window_gain import digest
import strict_history as strict
import strict_stats as stats


HERE = Path(__file__).resolve().parent
DESIGN = "d2cb1eac0fc94039f14b4c97399fe45323d84a07aaf287c5a82fc97c91fc6859"
BASELINE = "b5514910505b41f0f86214fed394144f8a8f78bb0bd9482d03feddce40a3f382"
PAIRS = 36
RECORDS = 2 * PAIRS
QUANTITIES = ("over_original", "over_buffer", "reduced_harm", "swap")


def reproduce(expected, **inputs):
    """Independently bind both earlier reports before exposing the score arrays."""
    size = len(inputs["archive"])
    require(
        size in (1, 2) and (size != 1 or expected == BASELINE), "wrong parent study"
    )
    step = (10882, 11394)[size - 1]
    path = dual.HERE / "evidence" / f"step-{step}.json"
    require(
        path.resolve() == path and sha(path) == expected, "unexpected two-length digest"
    )
    capture = []

    def take(**params):
        report, arrays = dual.reproduce(**params)
        capture.append(arrays)
        return report, arrays

    dynamic = []

    def observe(*args):
        scores = dual.calculate(*args)
        dynamic.append(scores[0])
        return scores

    checked = c.bind(dual.run, reproduce=take, calculate=observe)(**inputs)
    require(
        len(capture) == len(dynamic) == 1
        and sha(path) == expected
        and digest(checked) == digest(json.loads(path.read_bytes()))
        and checked["primary"] == 11394
        and checked["arm"] == "F2"
        and [row["step"] for row in checked["results"]] == [10882, 11394][:size],
        "two-length replay mismatch",
    )
    return checked, (*capture[0], dynamic[0])


def choice(full, near, cut):
    """Independent definition, using the shorter scan with its own coordinates."""
    best = max([k for _, _, k in full], default=0)
    minimum = max([4] + [k for _, _, k in near])
    allowed = best > minimum
    selected = full if allowed else tuple((p + cut, y, k) for p, y, k in near)
    require(
        strict.select(full, cut) == (selected, allowed), "different admission or crop"
    )
    return selected, allowed


def verify_stream(seq, bases, full, stats):
    cut = c.EXCHANGE
    counts = Counter(
        targets=c.TARGETS, admitted=0, changed=0, old_successor=0, extension_only=0
    )
    labels = seq[-c.TARGETS :]
    picked = []
    for row in full:
        cropped = dual.crop(row, cut)
        selected, allowed = choice(row, cropped, cut)
        counts["admitted"] += allowed
        counts["changed"] += int(c.choices(selected) != c.choices(cropped))
        remote = any(p < cut for p, _, _ in c.e.winners(selected))
        counts["old_successor"] += int(remote)
        counts["extension_only"] += int(allowed and not remote)
        picked.append(selected)
    require(
        counts["admitted"] == counts["old_successor"] + counts["extension_only"]
        and counts["changed"] <= counts["admitted"] <= c.TARGETS,
        "wrong admission counts",
    )
    stats.update(counts)
    stats["recipients_without_admission"] += int(not counts["admitted"])
    stats["recipients_without_vote_change"] += int(not counts["changed"])
    child = np.empty_like(bases)
    for k in np.ndindex(bases.shape[:-1]):
        losses, residual, error = c.verify_scores(picked, labels, bases[k])
        require(error < 2e-10 and abs(residual) < 1e-9, "different child likelihood")
        child[k] = losses[2]
    return child


def calculate(ids, bases, order):
    receipts = []
    totals = [Counter(), Counter()]
    lookup = c.bind(dual.stream, State=strict.State)

    def checked(seq, scores):
        rows, values = lookup(seq, scores)
        receipts.append(verify_stream(seq, scores, rows, totals[len(receipts) % 2]))
        return rows, values

    # The unmodified order check binds every full, clipped and swapped posting
    # to the independent scans from cache_131, before reporting any score.
    dynamic, static = c.bind(dual.calculate, stream=checked)(ids, bases, order)
    require(
        len(receipts) == RECORDS * 2
        and all(t["targets"] == RECORDS * c.TARGETS for t in totals),
        "incomplete history replay",
    )
    child = (
        np.stack(receipts, axis=1)
        .reshape(len(bases), PAIRS, 2, 2, 2, c.TARGETS)
        .swapaxes(3, 4)
    )
    require(child.shape == dynamic.shape == static.shape, "wrong score axes")
    return (child, dynamic, static), dict(
        intact=dict(totals[0]), exchanged=dict(totals[1])
    )


def criteria(table):
    main = table["scores"]["neural65"]
    primary = all(main[k]["ci95"][0] > 0 for k in QUANTITIES)
    attribution = all(main[k]["ci95"][0] > 0 for k in ("over_static", "over_child"))
    return dict(joint=primary, length_weighting=primary and attribution)


def run(*, expected, **inputs):
    require(
        sha(HERE / "DESIGN.md") == DESIGN and torch.get_num_threads() == 1,
        "changed design",
    )
    original, (ids, bases, values, dynamic) = reproduce(expected, **inputs)
    result, counts = calculate(ids, bases, original["posting_order"])
    out = []
    previous = None
    for ref, arrays in zip(
        original["results"],
        zip(bases, values, dynamic, *result, strict=True),
        strict=True,
    ):
        summary = stats.summarize(*arrays, previous=previous)
        for name in dual.NEURAL:
            require(
                summary["original_risk"][name]
                == ref["comparisons"]["recipient_risk"][name],
                "different original harm",
            )
        out.append(
            dict(
                step=ref["step"],
                primary=ref["primary"],
                comparisons=summary,
                decision=criteria(summary) if ref["primary"] else None,
            )
        )
        previous = arrays
    return dict(
        version="strict-history-v1",
        study=DESIGN,
        parent=expected,
        cache=inputs["cache"],
        code=digest(
            [
                sha(p)
                for p in [Path(__file__), Path(strict.__file__), Path(stats.__file__)]
            ]
        ),
        targets=RECORDS * c.TARGETS,
        seed=42,
        primary=11394,
        split="training diagnostic",
        eligible_for_selection=False,
        arm="F2",
        original_order=original["posting_order"],
        loss_cap=log(2) / c.TARGETS,
        counts=counts,
        results=out,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        parser.add_argument(
            "--" + name,
            type=Path if name == "archive" else str,
            nargs="+",
            required=True,
        )
    for name in ("cache", "expected"):
        parser.add_argument("--" + name, required=True)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
