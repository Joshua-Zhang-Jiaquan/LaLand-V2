"""Compare the independent row commitments against the actual CPU training input functions."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from cycle_four import replay
from state_loop.recipe import Recipe, design
from state_observe import Address, sampler
from state_observe.rank import _inspect, _observe
from training.objective import inputs, placements
from vocab_qualify.protocol import check, pin
from . import Packets, inventory, m


def observe(packet, address, recipe):
    n, start, step = address.width, address.begin, address.step
    portion = packet.rows[start : start + 16]
    result = []
    for rank in range(m.WORLD):
        rows = []
        layout = placements(portion, rank, m.WORLD, packed=False)
        check(layout == [[j] for j in address.members(rank)], "different rank layout")
        for members in layout:
            tensors, linked, seeds = inputs(
                packet, start, members, step, torch.device("cpu"), recipe
            )
            check(seeds == [42 + 64 * step + members[0]], "different row seed")
            actual = _observe(tensors, linked, False, n, recipe.arm, seeds[0])
            rows.append(_inspect(actual, n))
        result.append(address.pair(rank, rows))
    return result


def compare(source, expected):
    """Rebuild the 120-update digest directly from the trainer. Do not load student parameters."""
    check(type(source) is Packets and pin(expected), "missing input commitment")
    width = source.width
    begin = m.START[width]
    recipe = Recipe(**design("P1", begin + 120))
    check(
        all(
            (r["model"], r["architecture"]["decoder"], r["seed"])
            == (recipe.model, recipe.architecture["decoder"], recipe.seed)
            for arm in ("P2", "D1", "D2")
            for r in [design(arm, begin + 120)]
        ),
        "incompatible input policies",
    )
    seq = []
    for name in source.names:
        packet, actual = source(name)
        for pos in range(0, len(packet.rows), 16):
            step = begin + len(seq) + 1
            at = Address.reviewed(packet, source.releases, step=step, begin=pos)
            check(actual == at.release and pos == replay.ROWS[step - 1], "changed packet or offset")
            seq.append((at, observe(packet, at, recipe)))
            if len(seq) == 120:
                break
        del packet
    check(sampler(seq) == expected, "observed training inputs differ")
    labels = [v for _, ranks in seq for _, counts in ranks for v in counts]
    return dict(
        width=width,
        first=begin + 1,
        last=begin + 120,
        packets=len(source.names),
        steps=len(seq),
        rows=len(labels),
        annotated=sum(bool(v) for v in labels),
        labels=sum(labels),
        targets=sum(v or width for v in labels),
    )


if __name__ == "__main__":
    args = ArgumentParser(allow_abbrev=False)
    args.add_argument("--root", required=True, type=Path)
    args.add_argument("--width", required=True, type=int, choices=sorted(m.START))
    args.add_argument("--expected", required=True)
    ns = args.parse_args()
    torch.set_num_threads(1)
    print(compare(Packets(ns.root, ns.width, inventory(ns.root)), ns.expected))
