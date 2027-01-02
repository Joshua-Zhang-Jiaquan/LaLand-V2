"""Replay ordinary terms only. Stdout is a single anonymous aggregate."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from ordinary_backoff import LEVELS, SLICE, SOURCES, check, score, wire

from . import EFFECTS, FIELDS, VIEWS, header, margins, parent
from .measure import explain
from .table import verify


class Panel:
    """All accumulators are additive. No row or ID leaves add()."""

    def __init__(self):
        self.count = 0
        self.data = {name: {k: {g: np.zeros(4) for g in groups}
                            for k, groups in margins(name).items()} for name in EFFECTS}
        self.levels = np.zeros(len(LEVELS))
        self.slots = {s: np.zeros(len(LEVELS)) for s in ("first", "other")}
        self.support = np.zeros((3, 3), dtype=np.int64)

    def emit(self, name, tags, values):
        for k, g in tags.items():
            self.data[name][k][g] += (1, *values)

    def add(self, terms, coverage):
        check(terms.shape == (7,256) and len(coverage) == 3, "incomplete policy")
        self.count += 256
        self.levels += terms.sum(axis=1)
        for slot in self.slots:
            self.slots[slot] += terms[:, SLICE[slot]].sum(axis=1)
        self.support += [[x["four"], x["short"], x["hits"]] for x in coverage]

    def finish(self):
        def cell(x):
            return dict(n=int(x[0]), **dict(zip(FIELDS, (x[1:] / self.count).tolist(), strict=True)))

        effects = {}
        for name, groups in self.data.items():
            effects[name] = {k:{g:cell(x) for g,x in group.items()} for k,group in groups.items()}
            effects[name]["total"] = cell(sum(groups["gate"].values()))
        slots = {}
        for slot, a in self.slots.items():
            n = self.count // 32 * (1 if slot == "first" else 31)
            level = dict(zip(LEVELS, (a/n).tolist(), strict=True))
            slots[slot] = {k:level[a]-level[b] for k,(a,b) in EFFECTS.items()}
        support = {k:dict(zip(("exact","short","covered"), row.tolist(), strict=True))
                   for k,row in zip(VIEWS,self.support,strict=True)}
        return dict(levels=dict(zip(LEVELS, (self.levels/self.count).tolist(), strict=True)),
                    support=support, slots=slots, effects=effects)


def collect(root, pilot, endpoint, private, receipt, shared, primary, base):
    old = parent()
    check(receipt == old["terms"], "wrong archive witness")
    # The original recovery performs all source joins and identity checks.
    # Its historical environment imports Torch for verification only.
    from ordinary_terms.capture import replay

    docs, keys, losses, common = replay(
        root, pilot, endpoint, private, receipt, shared=shared,
        primary=primary, base=base, include_shared=True)
    keep = score.roster(keys, common)
    native = losses["native"]
    check(native.dtype == np.float64 and native.shape == (256,256) and not native.flags.writeable
          and docs.dtype == np.dtype("<u4") and docs.shape == (256,16384)
          and not docs.flags.writeable, "wrong input dimensions or custody")
    pool, domains = Panel(), {d:Panel() for d in SOURCES}
    for k,i in enumerate(keep):
        j = keep[k ^ 1]
        check(i != j and keys[i][0] == keys[j][0], "changed exchange partner")
        domain = domains[keys[i][0]]
        def emit(*args):
            domain.emit(*args)
            pool.emit(*args)
        terms, coverage = explain(docs[i], docs[j], native[i], emit)
        domain.add(terms, coverage)
        pool.add(terms, coverage)
        if not (k+1)%60:
            print(k+1, "documents verified", file=sys.stderr, flush=True)
    result = dict(header(old), pooled=pool.finish(),
                  by_domain={d:p.finish() for d,p in domains.items()})
    return verify(result)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    for key in ("root","pilot","endpoint","private","shared","primary","base"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--receipt", required=True)
    sys.stdout.buffer.write(wire(collect(**vars(parser.parse_args()))))
