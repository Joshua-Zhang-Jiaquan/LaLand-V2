"""State overlap and mandatory K/V payload work. No tensor or workload inputs."""

import csv
from dataclasses import dataclass
from itertools import product
import sys

SPANS = (16384, 65536, 131072, 262144, 524288)
# controls.config.preset: layers, grouped K/V heads, head width.
SHAPES = {"200m": (28, 2, 64), "1b": (36, 4, 64)}
BATCHES = (1, 8)
CHUNK, DECODE, BLOCK, PAGE = 4096, 256, 32, 16
GIB = 1 << 30


@dataclass(frozen=True)
class Ledger:
    """Units are positions for paired K/V or vectors for one of K and V."""

    calls: int
    final: int
    live: int
    peak_at: int
    history_cat: int
    partial_cat: int
    clone_vectors: int
    fresh_vectors: int

    def amounts(self, size, batch):
        if size not in SHAPES or type(batch) is not int or batch not in BATCHES:
            raise ValueError("unsupported shape")
        layers, heads, width = SHAPES[size]
        vec = 2 * batch * layers * heads * width  # BF16, one of K or V
        copies = 2 * (self.history_cat + self.partial_cat) + self.clone_vectors
        return dict(
            final_bytes=2 * self.final * vec,
            peak_floor_bytes=2 * self.live * vec,
            cat_bytes=2 * (self.history_cat + self.partial_cat) * vec,
            clone_bytes=self.clone_vectors * vec,
            copy_floor_bytes=copies * vec,
            allocation_floor_bytes=(copies + self.fresh_vectors) * vec,
        )


def _append(chunks, begin, end):
    """Mirror Pages.append. Charge the entire destination of each intermediate cat."""
    copied = 0
    while chunks:
        i, j = chunks[-1]
        if ((j - i) // PAGE).bit_length() > ((end - begin) // PAGE).bit_length():
            break
        chunks = chunks[:-1]
        begin = i
        copied += end - begin
    return chunks + ((begin, end),), copied


def account(span, family, path, *, split_tail=DECODE):
    """Account for one pass. Only 'split' changes the native full prefill boundary."""
    if type(span) is not int or span not in SPANS or family not in ("dense", "sparse", "hybrid"):
        raise ValueError("unsupported grid")
    if path not in ("full", "prompt", "served", "split"):
        raise ValueError("unknown path")
    if (
        type(split_tail) is not int
        or not 0 < split_tail < CHUNK
        or split_tail % BLOCK
        or (path != "split" and split_tail != DECODE)
    ):
        raise ValueError("only a block-aligned split inside the last chunk")
    tail = {"full": 0, "prompt": DECODE, "served": DECODE, "split": split_tail}[path]
    stop = span - tail
    widths = [min(CHUNK, stop - i) for i in range(0, stop, CHUNK)]
    if path == "served":
        widths.extend([1] * DECODE)
    if path == "split":
        widths.append(tail)

    # A new chunk always ends at the new offset. An identical interval across
    # states is therefore the very same storage. Overlapping ranges can differ.
    state = prompt = block_entry = ()
    offset = peak = peak_at = history = partial = clones = fresh = 0
    for n in widths:
        end = offset + n
        if path == "served" and offset >= stop:
            if offset == stop:
                prompt = state  # serving._serving_call retains its original Context
            if offset % BLOCK == 0:
                block_entry = state  # inference.generate retains ctx across read
        if family == "dense":
            if offset:
                history += end  # torch.cat for K and V
            else:
                fresh += n  # the first rotated K is kept directly
                clones += n  # first V is cloned out of packed QKV
            new = ((0, end),)
        else:
            r = offset % BLOCK
            sealed = state[:-1] if r else state
            if r:
                partial += r + n  # concatenate both partial tensors with one new token
            if end % BLOCK:
                clones += 2 * (end % BLOCK)
                new = sealed + ((offset - r, end),)
            else:
                # Each aligned prefill introduces a fresh K/V pair. Decode's
                # just-completed block is already charged to the partial cat.
                if not r:
                    fresh += 2 * n
                new, copied = _append(sealed, offset - r, end)
                history += copied

        # Control.hidden_causal still owns the incoming state when next_state
        # holds all layer caches. Count this witness, omitting inner temporaries.
        live = sum(j - i for i, j in set(prompt + block_entry + state + new))
        if live > peak:
            peak, peak_at = live, end
        state, offset = new, end
    return Ledger(len(widths), offset, peak, peak_at, history, partial, clones, fresh)


def report():
    """CSV rows are per pass. Sparse and hybrid have identical K/V bookkeeping."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    paths = ("full", "prompt", "served", "split")
    columns = ("span", "family", "path", "size", "batch", "calls", "peak_at")
    writer.writerow((*columns, *account(SPANS[0], "dense", "full").amounts("200m", 1)))
    for span, family, path in product(SPANS, ("dense", "sparse"), paths):
        ledger = account(span, family, path)
        for size, batch in product(SHAPES, BATCHES):
            cell = (span, family, path, size, batch, ledger.calls, ledger.peak_at)
            writer.writerow((*cell, *ledger.amounts(size, batch).values()))


if __name__ == "__main__":
    report()
