"""Apply the order rule to registered development inputs without loading a model."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from bridge_probe.control import lexical
from cycle_four import layout
from data import check
from evaluation.long_context import digest
from . import VERSION, lookup

PANEL = "455dda4029b34952ab08e18054c56c4d6c31255749b4ebe0930af63812ab2c50"
CONDITIONS = ("intact", "removed", "updated", "unrelated")


def trials(docs):
    for d, domain in enumerate(layout.dev.DOMAINS[:2]):
        for i in range(20):
            ordinal = layout._ordinal(d, i)
            inputs, targets, pos = layout.probe(
                docs[d, layout.FIRST + i],
                layout.WIDTH,
                ordinal,
                4200 + d * 100 + ordinal,
            )
            check(
                inputs.shape == (4, 16352) and targets.shape == (4, 4),
                "wrong development controls",
            )
            yield domain, i, inputs, targets, pos


def checked(x, steps, *, full=True):
    pages = torch.from_numpy(x.astype("int32")).view(len(x), -1, 16)
    paths = lookup(pages, torch.tensor(steps) // 16)
    out = [p.tolist() for p in paths]
    # Independent exact-ID implementation reads only the strictly earlier tokens.
    for i, example in enumerate(x):
        for j, n in enumerate(steps):
            pair = out[0][i][j]
            if full or out[1][i][j]:
                check(
                    tuple(pair) == lexical(example[:n]),
                    "disagreement with dense prefix oracle",
                )
            cue = example[n - 4 : n]

            def tally(index):
                page = example[16 * index : 16 * (index + 1)]
                return sum(np.array_equal(page[a : a + 4], cue) for a in range(12))

            vote = [tally(v) for v in pair]
            eligible = vote == [1, 1]
            check(
                eligible == out[1][i][j]
                and (sorted(pair, reverse=True) if eligible else pair) == out[2][i][j]
                and (sorted(pair) if eligible else pair) == out[3][i][j],
                "inconsistent eligibility or chronological order",
            )
    return paths


def counters(paths):
    native, eligible, newer, older = paths
    return Counter(
        queries=eligible.numel(),
        eligible=int(eligible.sum()),
        later_changes=int((native != newer).any(-1).sum()),
        earlier_changes=int((native != older).any(-1).sum()),
    )


def evaluate(pilot):
    check(layout.commitment(pilot, True) == PANEL, "registration mismatch")
    docs = layout._documents(pilot)
    selected, _ = layout._select(docs, layout._lengths(pilot))
    bindings = {name: Counter() for name in CONDITIONS}
    natural = {}
    proof = []
    for domain, i, x, _, pos in trials(docs):
        paths = checked(x, [x.shape[1]])
        proof.append([domain, i, layout.dev._digest(x), *[v.tolist() for v in paths]])
        for k, name in enumerate(CONDITIONS):
            sample = tuple(v[k : k + 1] for v in paths)
            row = counters(sample)
            if name == "updated":
                # Only the outcome accounting uses the controlled write positions.
                last = (len(x[k]) - 128) // 16
                prev = pos // 16
                row.update(both=int(set(sample[0].flatten().tolist()) == {prev, last}))
                for index, r in ((0, "native"), (2, "later"), (3, "earlier")):
                    row[r + "_newest_first"] = int(sample[index][0, 0, 0] == last)
                    row[r + "_stale_first"] = int(sample[index][0, 0, 0] == prev)
            bindings[name].update(row)
    cuts = list(range(16384 - 256, 16384, 32))
    for d, domain in enumerate(layout.dev.DOMAINS):
        sample = docs[d, selected[d]]
        check(sample.shape == (59, 16384), "incomplete documents")
        result = Counter()
        for i in range(0, len(sample), 4):
            paths = checked(sample[i : i + 4], cuts, full=False)
            proof.append([domain, i, *[v.tolist() for v in paths]])
            result.update(counters(paths))
        natural[domain] = result
    for item in [*bindings.values(), *natural.values()]:
        check(
            item["later_changes"] + item["earlier_changes"] == item["eligible"],
            "unpaired eligibility",
        )
    return dict(
        version=VERSION,
        split="development",
        panel=PANEL,
        route_digest=digest(proof),
        bindings=bindings,
        natural=natural,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(cli.parse_args().pilot), indent=2, sort_keys=True, allow_nan=False
        )
    )
