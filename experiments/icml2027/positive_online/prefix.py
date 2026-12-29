"""Functional append over caller-owned K/V pages. Only complete chunks receive summaries."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .kernel import Spec, Step, Transition, compose, fold


@dataclass(frozen=True, slots=True, eq=False)
class Node:
    start: int
    stop: int
    summary: Transition
    parts: tuple
    children: tuple


class Read(NamedTuple):
    state: torch.Tensor
    ids: torch.Tensor
    tokens: torch.Tensor
    work: dict


class Bank(NamedTuple):
    state: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    tokens: torch.Tensor
    ids: torch.Tensor
    work: dict


def _inputs(k, v, f, w):
    if (
        k.ndim != 5
        or k.shape != v.shape
        or k.device.type != "cpu"
        or v.device.type != "cpu"
        or k.dtype not in (torch.float32, torch.bfloat16)
        or k.dtype != v.dtype
        or k.size(3) != 16
        or min(k.size(0), k.size(2), k.size(4)) <= 0
        or not all(torch.isfinite(t.detach()).all() for t in (k, v))
    ):
        raise ValueError("need matching finite CPU K/V [B,P,H,16,D] in FP32 or BF16")
    b, p, h, _, d = k.shape
    for t in (f, w):
        if t is not None and (
            t.shape != (b, p, h, 2 * d, 1)
            or t.dtype != torch.float32
            or t.device.type != "cpu"
            or not ((t >= 0) & (t <= 1)).all()
        ):
            raise ValueError("expected diagonal FP32 probability factors")
    return Spec(b, h, d, k.dtype, f is not None, w is not None)


def _addresses(b, size, pos, chosen, recent, one_based):
    if (
        pos.dtype != torch.long
        or pos.device.type != "cpu"
        or pos.ndim not in (1, 2)
        or type(recent) is not bool
        or type(one_based) is not bool
    ):
        raise ValueError("expected CPU int64 boundaries")
    if pos.ndim == 1:
        pos = pos[None].expand(b, -1)
    if pos.size(0) != b or not pos.size(1) or not ((pos >= 0) & (pos <= size)).all():
        raise ValueError("invalid prefix lengths")
    ids = pos.new_full((*pos.shape, 3), -1)
    if recent:
        ids[..., 0] = pos - 1
    if chosen is not None:
        if (
            chosen.dtype != torch.long
            or chosen.device.type != "cpu"
            or chosen.ndim != 3
            or chosen.shape[:2] != pos.shape
            or chosen.size(2) > 2
            or not ((chosen >= int(one_based) - 1) & (chosen <= size)).all()
        ):
            raise ValueError("expected up to two history IDs per block")
        ids[..., 1 : 1 + chosen.size(2)] = chosen - int(one_based)
    order = ids.sort(-1).values
    if (ids >= pos[..., None]).any() or (
        (order[..., 1:] == order[..., :-1]) & (order[..., 1:] >= 0)
    ).any():
        raise ValueError("duplicate or noncausal exact page")
    return pos, ids


class _Program:
    """Collect only disjoint summary references or clipped raw views in time order."""

    def __init__(self, row, stop, exact, work):
        self.row, self.stop = row, stop
        self.holes = tuple(i for i in exact if i >= 0)
        self.work = work
        self.steps = []
        self.args = []
        self.cursor = 0

    def _row(self, t):
        return t if t.size(0) == 1 else t[self.row : self.row + 1]

    def complete(self, node):
        if self.cursor != node.start:
            raise ValueError("summary gap or repeated page")
        self.steps.append(Step(0, ()))
        self.args.extend(self._row(t) for t in node.summary if t is not None)
        self.work["summaries"] += 1
        self.cursor = node.stop

    def raw(self, start, stop, parts):
        if start != self.cursor or not start < stop <= self.stop:
            raise ValueError("invalid partial chunk")
        skip = tuple(i - start for i in self.holes if start <= i < stop)
        n = stop - start
        visible = n
        seen = 0
        for part in parts:
            if not visible:
                break
            length = part[0].size(1)
            used = min(visible, length)
            for t in part:
                x = self._row(t)
                self.args.append(x if used == length else x[:, :used])
            seen += 1
            visible -= used
        if visible:
            raise ValueError("missing clean pages")
        self.steps.append(Step(seen, skip))
        self.cursor = stop
        self.work["partials"] += 1
        self.work["visible_local_pages"] += n
        self.work["contracted_local_pages"] += n - len(skip)
        self.work["pieces"] += seen

    def visit(self, node):
        if node.start >= self.stop:
            return
        if node.stop <= self.stop and not any(node.start <= i < node.stop for i in self.holes):
            self.complete(node)
        elif node.children:
            for child in node.children:
                self.visit(child)
        else:
            self.raw(node.start, min(self.stop, node.stop), node.parts)


@dataclass(frozen=True, slots=True, eq=False)
class Prefix:
    chunk: int = 16
    size: int = 0
    spec: Spec | None = None
    roots: tuple = ()
    tail: tuple = ()
    anchor: torch.Tensor | None = None

    def __post_init__(self):
        if type(self.chunk) is not int or self.chunk < 1:
            raise ValueError("expected positive integer chunk size")

    def append(self, k, v, *, forget=None, write=None):
        """Borrow clean, immutable raw pages. Return a new snapshot."""
        spec = _inputs(k, v, forget, write)
        if self.spec is not None and spec != self.spec:
            raise ValueError("cannot change geometry or gating policy mid-prefix")
        sizes = [0]
        left = k.size(1)
        room = self.chunk - self.size % self.chunk
        while left:
            length = min(room, left)
            sizes.append(length)
            left -= length
            room = self.chunk
        split = [t.split(sizes, dim=1) for t in (k, v, forget, write) if t is not None]
        anchor = self.anchor if self.anchor is not None else torch.zeros((), dtype=torch.float32)
        for slices in split:
            anchor = anchor + slices[0].sum(dtype=torch.float32)
        roots = list(self.roots)
        tail = self.tail
        cursor = self.size
        for i, n in enumerate(sizes[1:], 1):
            tail = (*tail, tuple(t[i] for t in split))
            cursor += n
            if cursor % self.chunk:
                continue
            x = fold(
                spec,
                spec.batch,
                (Step(len(tail), ()),),
                None,
                [t for piece in tail for t in piece],
            )
            node = Node(cursor - self.chunk, cursor, x, tail, ())
            while roots and roots[-1].stop - roots[-1].start == node.stop - node.start:
                left = roots.pop()
                node = Node(
                    left.start, node.stop, compose(left.summary, node.summary), (), (left, node)
                )
            roots.append(node)
            tail = ()
        return Prefix(self.chunk, cursor, spec, tuple(roots), tail, anchor)

    def read(self, pos, chosen=None, *, recent=True, one_based=False):
        """Compute exactly the positive background. No K/V fetch outside this snapshot."""
        if self.spec is None:
            raise ValueError("append typed tensors before the first query")
        b = self.spec.batch
        pos, ids = _addresses(b, self.size, pos, chosen, recent, one_based)
        work = dict(
            queries=pos.numel(),
            summaries=0,
            partials=0,
            visible_local_pages=0,
            contracted_local_pages=0,
            pieces=0,
            inputs=0,
        )
        states = []
        for row in range(b):
            for stop, exact in zip(pos[row].tolist(), ids[row].tolist(), strict=True):
                program = _Program(row, stop, exact, work)
                for root in self.roots:
                    program.visit(root)
                    if program.cursor == stop:
                        break
                if program.cursor < stop:
                    program.raw(self.size - self.size % self.chunk, stop, self.tail)
                if program.cursor != stop:
                    raise ValueError("incomplete prefix")
                work["inputs"] += len(program.args)
                state = fold(self.spec, 1, program.steps, self.anchor, program.args).state
                states.append(state)
        result = torch.cat(states, dim=0).view(b, pos.size(1), *states[0].shape[1:])
        return Read(result, ids, 16 * (pos - (ids >= 0).sum(-1)), work)

    def _page(self, row, index):
        if index < 0:
            blank = torch.zeros((self.spec.heads, 16, self.spec.width), dtype=self.spec.dtype)
            return blank, blank
        start = self.size - self.size % self.chunk
        parts = self.tail
        if index < start:
            node = next(n for n in self.roots if n.start <= index < n.stop)
            while node.children:
                left, right = node.children
                node = left if index < left.stop else right
            start = node.start
            parts = node.parts
        for x in parts:
            if index < start + x[0].size(1):
                return x[0][row, index - start], x[1][row, index - start]
            start += x[0].size(1)
        raise ValueError("page outside the raw archive")

    def partition(self, pos, chosen=None, *, recent=True, one_based=False):
        """Use the same raw page views for the original exact K/V lane order."""
        state, ids, count, work = self.read(pos, chosen, recent=recent, one_based=one_based)
        b, q, _ = ids.shape
        pages = [
            self._page(row, index) for row in range(b) for index in ids[row].flatten().tolist()
        ]

        def build(group):
            # A lane-only loss must also return zero gradients to every unused
            # cut, even for an all-padding read. Touch just one slot per lane.
            if self.anchor.requires_grad:
                first = group[0] + self.anchor.to(dtype=self.spec.dtype)
                group = (first, *group[1:])
            data = torch.stack(group).view(b, q, 3, self.spec.heads, 16, self.spec.width)
            return data.transpose(2, 3).flatten(3, 4)

        keys, values = (build(group) for group in zip(*pages, strict=True))
        valid = (ids >= 0).repeat_interleave(16, -1)
        work["exact_pages"] = int((ids >= 0).sum())
        return Bank(state, keys, values, valid, count, ids, work)
