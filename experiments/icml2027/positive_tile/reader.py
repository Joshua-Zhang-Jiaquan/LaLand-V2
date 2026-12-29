"""Group local contractions in tiles, retaining the original immutable checkpoint structure."""

from dataclasses import dataclass
from typing import NamedTuple
import torch
from torch.autograd.function import once_differentiable

from positive_online.prefix import Prefix, Read, _addresses, _Program
from positive_online.kernel import Spec
from . import plan, transform


class Tape(NamedTuple):
    spec: Spec
    summaries: int
    layout: plan.Layout
    paths: tuple


class _Tile(torch.autograd.Function):
    """Replay one tile from its borrowed views. No ancestor summary or page matrix is mutated."""

    @staticmethod
    def forward(ctx, tape, anchor, *inputs):
        ctx.tape = tape
        ctx.save_for_backward(*inputs)
        return transform.execute(tape, inputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        # The source Prefix links every append to a scalar through a zero-length split.
        zero = torch.zeros((), dtype=torch.float32) if ctx.needs_input_grad[1] else None
        inputs = [v.detach().requires_grad_(v.requires_grad) for v in ctx.saved_tensors]
        active = [j for j, t in enumerate(inputs) if t.requires_grad]
        grads = [None] * len(inputs)
        if active:
            with torch.enable_grad():
                result = transform.execute(ctx.tape, inputs)
                if result.requires_grad:
                    values = torch.autograd.grad(
                        result, [inputs[j] for j in active], dy, allow_unused=True
                    )
                    for j, g in zip(active, values, strict=True):
                        grads[j] = g
        return None, zero, *grads


class _Collector:
    """One row of a single immutable snapshot. Negative references encode full summaries."""

    visit = _Program.visit

    def __init__(self, prefix, row, work):
        self.prefix = prefix
        self.row = row
        self.work = work
        self.nodes = {}
        self.locals = {}
        self.pieces = {}
        self.paths = []

    def complete(self, node):
        if self.cursor != node.start or node.stop > self.stop:
            raise ValueError("invalid summary interval")
        self.path.append(~self.nodes.setdefault(node, len(self.nodes)))
        self.work["summaries"] += 1
        self.cursor = node.stop

    def raw(self, start, stop, parts):
        if self.cursor != start:
            raise ValueError("gap or overlap in local reads")
        r = plan.request(start, stop, self.stop, self.holes, self.prefix.mode)
        self.path.append(self.locals.setdefault(r, len(self.locals)))
        if start not in self.pieces or self.pieces[start][0] < r.length:
            self.pieces[start] = (r.length, parts)
        self.cursor = stop
        self.work["partials"] += 1
        self.work["visible_local_pages"] += r.length
        self.work["contracted_local_pages"] += r.kept

    def add(self, stop, ids):
        self.holes = tuple(k for k in ids if k >= 0)
        self.cursor = 0
        self.stop = stop
        self.path = []
        for root in self.prefix.roots:
            self.visit(root)
            if self.cursor == stop:
                break
        if self.cursor < stop:
            self.raw(
                self.prefix.size - self.prefix.size % self.prefix.chunk, stop, self.prefix.tail
            )
        if self.cursor != stop:
            raise ValueError("incomplete query")
        self.paths.append(tuple(self.path))

    def apply(self):
        inputs = [x[self.row] for n in self.nodes for x in n.summary if x is not None]
        offsets = {}
        cursor = 0
        for start, (length, parts) in self.pieces.items():
            offsets[start] = cursor
            left = length
            for part in parts:
                n = min(part[0].size(1), left)
                inputs.extend(x[self.row, :n] for x in part)
                self.work["pieces"] += 1
                cursor += n
                left -= n
                if not left:
                    break
            if left:
                raise ValueError("clipped page views did not fill a local interval")
        packed = plan.layout(self.locals, offsets)
        for k, v in packed.work.items():
            self.work[k] += v
        self.work["inputs"] += len(inputs)
        self.work["raw_pages"] += cursor
        self.work["unique_summaries"] += len(self.nodes)
        self.work["tiles"] += 1
        tape = Tape(self.prefix.spec, len(self.nodes), packed, tuple(self.paths))
        return _Tile.apply(tape, self.prefix.anchor, *inputs)


@dataclass(frozen=True, slots=True, eq=False)
class TiledPrefix(Prefix):
    tile: int = 32
    mode: str = "factor"

    def __post_init__(self):
        Prefix.__post_init__(self)
        plan.settings(self.tile, self.mode)

    def append(self, k, v, *, forget=None, write=None):
        nxt = Prefix.append(self, k, v, forget=forget, write=write)
        return type(self)(
            nxt.chunk, nxt.size, nxt.spec, nxt.roots, nxt.tail, nxt.anchor, self.tile, self.mode
        )

    def read(self, pos, chosen=None, *, recent=True, one_based=False):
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
            raw_pages=0,
            unique_summaries=0,
            groups=0,
            unique_locals=0,
            projected_pages=0,
            direct_pages=0,
            factored_terms=0,
            tiles=0,
        )
        outputs = []
        for i in range(b):
            states = []
            calls = list(zip(pos[i].tolist(), ids[i].tolist(), strict=True))
            for j in range(0, len(calls), self.tile):
                active = _Collector(self, i, work)
                for stop, exact in calls[j : j + self.tile]:
                    active.add(stop, exact)
                states.append(active.apply())
            outputs.append(torch.cat(states, dim=0))
        return Read(torch.stack(outputs), ids, 16 * (pos - (ids >= 0).sum(-1)), work)
