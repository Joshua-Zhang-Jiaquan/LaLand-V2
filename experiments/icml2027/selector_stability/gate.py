"""Hold support fixed and check sensitivity to any single visible-ID erasure."""

from typing import NamedTuple

import torch
from chain_pointer.reader import Pair, N
from evidence_guard.gate import active, decide, require
from pair_pointer import frozen_reader
from selective_copy import frozen_rules, observe

RULES = ("native", "mixed", "complete", "majority", "joint", "joint_expanded", "stable")


class Decisions(NamedTuple):
    keep: dict
    changes: torch.Tensor
    votes: torch.Tensor


def validate(pair, top):
    n = len(top)
    require(
        isinstance(pair, Pair)
        and n > 0
        and top.shape == (n, 4)
        and pair.visible.shape == (n, N)
        and pair.tokens.shape == (n, 2, N)
        and pair.positions.shape == (n, 2)
        and all(x.device.type == "cpu" and x.dtype == torch.long for x in (*pair, top))
        and (pair.visible >= 0).all()
        and (pair.positions[:, 0] >= 0).all()
        and (pair.positions[:, 1] >= -1).all()
        and (pair.positions[:, 0] != pair.positions[:, 1]).all()
        and (pair.tokens >= -1).all()
        and ((pair.tokens >= 0) == (pair.positions >= 0)[..., None]).all()
        and (top >= -1).all(),
        "invalid address comparison",
    )
    require(
        (top.lt(0) | (top[..., None] == pair.tokens.flatten(1)[:, None]).any(-1)).all(),
        "proposal outside support",
    )


@torch.inference_mode()
def erased_votes(net, chosen, top):
    """One fresh symbol per row. Reuse only the immutable selected source IDs and chronology."""
    validate(chosen, top)
    slots = active(net)
    require(torch.equal(slots, torch.arange(len(slots)) < 4), "different trained destinations")
    # Each variant has only one erasure, so the same fresh symbol works for all N.
    high = torch.maximum(chosen.visible.amax(-1), chosen.tokens.flatten(1).amax(-1))
    require((high < torch.iinfo(high.dtype).max).all(), "no fresh ID")
    visible = chosen.visible[:, None].expand(-1, N, -1).clone()
    visible.diagonal(dim1=1, dim2=2).copy_((high + 1)[:, None].expand(-1, N))
    tests = Pair(
        visible.flatten(0, 1),
        chosen.tokens.repeat_interleave(N, dim=0),
        chosen.positions.repeat_interleave(N, dim=0),
    )
    votes = []
    for start in range(0, len(tests.visible), 128):
        sub = Pair(*(x[start : start + 128] for x in tests))
        votes.append(net(sub).top(sub)[:, slots])
    return torch.cat(votes).reshape(-1, N, len(top[0]))


class Gates:
    """The companion and its cutoff were fit on synthetic training pairs alone."""

    def __init__(self):
        self.other = frozen_reader()
        self.rules = frozen_rules()

    @torch.inference_mode()
    def decisions(self, net, original, chosen, top):
        validate(original, top)
        require(
            torch.equal(original.visible, chosen.visible)
            and torch.equal(original.positions[:, 0], chosen.positions[:, 0])
            and (
                (original.positions[:, 1] == chosen.positions[:, 1]) | (chosen.positions[:, 1] < 0)
            ).all()
            and (chosen.tokens[chosen.valid] == original.tokens[chosen.valid]).all(),
            "support changed",
        )
        votes = erased_votes(net, chosen, top)
        changes = (votes != top[:, None]).any(-1).sum(-1)
        guard = decide(chosen.visible, top, "majority")
        complete = guard.complete
        _, proposals, features = observe(self.other, original)
        agree = complete & (proposals == top).all(-1)
        keep = dict(
            native=torch.zeros_like(complete),
            mixed=torch.ones_like(complete),
            complete=complete,
            majority=guard.accepted,
            **{
                name: agree & self.rules[name].decide(features)
                for name in ("joint", "joint_expanded")
            },
            stable=complete & (changes == 0),
        )
        require(tuple(keep) == RULES, "missing gate")
        return Decisions(keep, changes, votes)

    @torch.inference_mode()
    def score(self, frozen, items):
        """Run the published selector exactly once and preserve its mixture weights."""
        from chain_dev import mix

        mass, top, use = frozen.address(items)
        original = mix.collect(items)
        # Reconstruct the selected subset from the recorded bit, with no second selector call.
        ids = mass.ids.reshape_as(original.tokens)
        pos = original.positions.clone()
        pos[~use, 1] = -1
        chosen = Pair(original.visible, ids, pos)
        return mass, top, use, self.decisions(frozen.reader, original, chosen, top)
