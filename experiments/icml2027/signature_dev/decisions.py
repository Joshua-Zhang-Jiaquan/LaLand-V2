"""Shared-bank observation with no labels or task metadata at decision time."""

from dataclasses import dataclass

import numpy as np
import torch

from chain_dev import mix
from chain_transfer import audit, selector
from data import check
from signature_gate import core


@dataclass(frozen=True)
class Decision:
    key: bytes
    eligible: bool
    seen: bool
    affine: bool
    lookup: bool


def decide(model, gate, features, proposals):
    key = core.vector(features)
    ok = core.complete(proposals)
    score = model.score(key, ok)
    margins = core.signs(key, score, model, gate)
    affine, lookup = gate.choose(score)
    seen = ok and key in model.table
    check(
        (not (affine or lookup) or ok)
        and (not lookup or seen)
        and (affine, lookup) == tuple(x > 0 for x in margins),
        "ineligible switch",
    )
    return Decision(key, ok, seen, affine, lookup)


class Observer:
    def __init__(self, reader, model, gate):
        self.reader = reader
        self.model = model
        self.gate = gate
        self.traces = []

    def address(self, items):
        pair = mix.collect(items)
        x = selector.features(pair).long()
        check(np.array_equal(x.numpy(), audit.independent_features(pair)), "reader input mismatch")
        mass, top, use = self.reader.address(items)
        check(top.shape == (len(items), 4) and x.shape == (len(items), 16), "wrong observations")
        decisions = [
            decide(self.model, self.gate, row, ids)
            for row, ids in zip(x.tolist(), top.tolist(), strict=True)
        ]
        self.traces.append((mass, top, use, decisions))
        return mass, top, use

    def text(self, rule):
        check(rule in core.RULES and len(self.traces) == 256, "expected two text lengths")
        return [
            (mass, top, use, torch.tensor([getattr(d, rule) for d in flags], dtype=torch.bool))
            for mass, top, use, flags in self.traces
        ]

    def generated(self):
        check(
            len(self.traces) == 752 and all(len(x[-1]) == 1 for x in self.traces),
            "expected one decision per query",
        )
        return [item[-1][0] for item in self.traces]


def coverage(decisions):
    check(decisions, "empty decision population")
    return dict(
        queries=len(decisions),
        eligible=sum(q.eligible for q in decisions),
        seen_eligible=sum(q.seen for q in decisions),
        **{
            k: dict(
                accepted=sum(getattr(q, k) for q in decisions),
                seen=sum(getattr(q, k) and q.seen for q in decisions),
                distinct=len({q.key for q in decisions if getattr(q, k)}),
            )
            for k in core.RULES
        },
    )
