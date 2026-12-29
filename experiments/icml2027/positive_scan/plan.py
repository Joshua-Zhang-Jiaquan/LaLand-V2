"""CPU integer plans for positive prefix exclusion. No page payload enters the planner."""

from typing import NamedTuple

import torch


class Layout(NamedTuple):
    batch: int
    pages: int
    offsets: tuple
    nodes: int


def layout(batch, pages):
    """Flatten levels, with row zero reserved for the identity transition."""
    if type(batch) is not int or batch <= 0 or type(pages) is not int or pages < 0:
        raise ValueError("expected a positive batch and a nonnegative number of pages")
    offsets = []
    next_node = 1
    n = pages
    while n:
        offsets.append(next_node)
        next_node += batch * n
        n //= 2
    return Layout(batch, pages, tuple(offsets), next_node)


def cover(start, stop):
    """Canonical left-to-right cover by maximal aligned complete dyadic ranges."""
    while start < stop:
        width = 1 << ((stop - start).bit_length() - 1)
        if start:
            width = min(width, start & -start)
        depth = width.bit_length() - 1
        yield depth, start >> depth
        start += width


def row_path(shape, row, stop, exact, gated):
    """Each edge carries indices into the write and diagonal multiplier trees."""
    if not 0 <= stop <= shape.pages or not 0 <= row < shape.batch:
        raise ValueError("read outside the prefix table")
    holes = sorted(i for i in exact if i != -1)
    if any(i < 0 or i >= stop for i in holes) or len(holes) != len(set(holes)):
        raise ValueError("exact IDs must be distinct historical pages")
    start = 0
    edges = []
    for limit in (*holes, stop):
        for depth, slot in cover(start, limit):
            node = shape.offsets[depth] + row * (shape.pages >> depth) + slot
            edges.append((node, node))
        if gated and limit < stop:
            # Suppress this leaf's write. It still decays every earlier term.
            edges.append((0, 1 + row * shape.pages + limit))
        start = limit + 1
    return edges


class Plan(NamedTuple):
    shape: Layout
    queries: int
    tiles: tuple
    visits: int
    padded: int


def make_plan(shape, positions, chosen, *, recent, one_based, gated, tile):
    """Accept [Q] or [B,Q] prefix lengths and up to two [B,Q,K] page nominations."""
    if (
        type(tile) is not int
        or tile < 1
        or any(type(v) is not bool for v in (recent, one_based, gated))
    ):
        raise ValueError("invalid tile width or option")
    if (
        positions.device.type != "cpu"
        or positions.dtype != torch.long
        or positions.ndim not in (1, 2)
    ):
        raise ValueError("expected CPU int64 positions")
    if positions.ndim == 1:
        positions = positions[None].expand(shape.batch, -1)
    b, q = positions.shape
    if b != shape.batch or q < 1 or bool(((positions < 0) | (positions > shape.pages)).any()):
        raise ValueError("invalid batched query boundaries")
    ids = torch.full((b, q, 3), -1, dtype=torch.long)
    if recent:
        ids[..., 0] = positions - 1
    if chosen is not None:
        if (
            chosen.device.type != "cpu"
            or chosen.dtype != torch.long
            or chosen.ndim != 3
            or chosen.shape[:2] != (b, q)
            or chosen.size(2) > 2
            or bool(((chosen < (0 if one_based else -1)) | (chosen > shape.pages)).any())
        ):
            raise ValueError("expected zero to two int64 nominations in a single ID convention")
        ids[..., 1 : 1 + chosen.size(2)] = chosen - int(one_based)
    tiles = []
    visits = padded = 0
    bounds = positions.reshape(-1).tolist()
    avoid = ids.view(-1, 3).tolist()
    for start in range(0, b * q, tile):
        end = min(start + tile, b * q)
        paths = [row_path(shape, i // q, bounds[i], avoid[i], gated) for i in range(start, end)]
        width = max(map(len, paths))
        visits += sum(map(len, paths))
        padded += (end - start) * width
        # Pads and an empty range both represent the constant (0,1).
        rows = [x + [(0, 0)] * (width - len(x)) for x in paths]
        edges = torch.tensor(rows, dtype=torch.long).view(end - start, width, 2)
        tiles.append(edges.permute(1, 2, 0).contiguous())
    return (
        Plan(shape, q, tuple(tiles), visits, padded),
        ids,
        16 * (positions - (ids >= 0).sum(-1)),
    )
