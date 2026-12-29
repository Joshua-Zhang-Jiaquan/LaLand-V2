"""Payload limits of an illustrative split of the 1B sparse and hybrid controls.

This is a count of stored, written or selected BF16 K/V bytes in the model.
No CUDA runtime, checkpoint, large request, case panel or token is used.
"""

from dataclasses import asdict, dataclass
import csv
from itertools import product
import sys

SPANS = (16384, 65536, 131072, 262144, 524288)
LAYERS, OUTSIDE, HEADS, WIDTH = 36, 22, 4, 64
PAGE, BLOCK, CUT, DECODE = 16, 32, 4096, 256


@dataclass(frozen=True)
class Row:
    span: int
    batch: int
    served: bool
    # Counts once per requested physical page position, including repetitions.
    old_prompt_slots_per_row: int
    decode_slots_per_row: int
    local_history: int
    external_history: int
    local_writes: int
    external_writes: int
    prompt_fetch_limit: int
    decode_fetch_limit: int
    decode_without_reuse_limit: int
    all_layers_one_bank: int
    all_layers_one_partial: int


def bound(n, batch, served):
    if (
        type(n) is not int
        or n not in SPANS
        or type(batch) is not int
        or batch not in (1, 8)
        or type(served) is not bool
    ):
        raise ValueError("use a registered geometry")
    unit = 2 * 2 * batch * HEADS * WIDTH
    tail = DECODE if served else 0
    prompt = n - tail
    # The first chunk has no preceding history. Each later chunk can require
    # two old selections per block plus a single old page for first recency.
    chunks_after_first = (prompt - 1) // CUT
    old = 2 * ((prompt - CUT) // BLOCK) + chunks_after_first
    decode = 3 * (tail // BLOCK)
    external = unit * OUTSIDE
    local = unit * (LAYERS - OUTSIDE)
    return Row(
        n,
        batch,
        served,
        old,
        decode,
        n * local,
        n * external,
        n * local,
        n * external,
        old * PAGE * external,
        decode * PAGE * external,
        decode * PAGE * external * BLOCK,
        3 * PAGE * unit * LAYERS,
        (BLOCK - 1) * unit * LAYERS,
    )


def main():
    writer = csv.DictWriter(sys.stdout, fieldnames=list(Row.__annotations__), lineterminator="\n")
    writer.writeheader()
    for cells in product(SPANS, (1, 8), (False, True)):
        writer.writerow(asdict(bound(*cells)))


if __name__ == "__main__":
    main()
