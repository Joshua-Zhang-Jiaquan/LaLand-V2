# Reuse lexical retrieval during checkpoint replay

[Prospective design](DESIGN.md) · [Row preparation](plan.py) · [Training adapter](runtime.py) · [Distributed CPU result](ddp.json)

## Why move the lookup?

The lexical model picks older pages from the clean preceding 16-token page. Its postings rank unigrams and adjacent pairs. Earlier pages can be chosen even if the model has no differentiable router. The fixed choice therefore depends only on the clean prefix, which streamed training already supplies. Activation checkpointing runs parts of the forward pass again during backward. The original code rebuilds the posting table at each of those visits. Precomputing the page IDs cannot replace any differentiable hidden state, attention, history, decoder or copy computation.

[Preparation](plan.py) works through the row in tiles of up to 4,096 positions. At each tile the native selector gets a single dense prefix view for fetching raw IDs. Its ordered predecessor rule still excludes later events and the automatically supplied recent page. Earlier blocks within a tile cannot see later tokens in the tile. Every shortlist is a contiguous vector of 16 signed 16-bit page numbers per 32 positions, so the persistent payload is one byte per training position. There are at most 32,768 pages. Even the largest page index fits in a signed 16-bit integer, and −1 remains available for an empty slot.

[The adapter](runtime.py) prepares one row, drops the posting table and decodes only the current segment's shortlist back to 64-bit IDs. Its explicit scope must span one forward and the complete backward. It checks the input tensor version, original segment contents, positions, per-segment replay and loss and parameter gradient hooks. It releases route storage and hooks even on exceptions. A private binding changes only the lexical dependency of the native preparation function. The ordinary pointer still uses its own raw-ID archive. Outside the scope the model delegates to the original implementation.

This intervention requires fixed lexical routing and known clean training IDs. No inference, packed training, learned selector, pilot or campaign worker imports the new adapter. Reusing a routing decision that depends on learned, randomized or perturbed features would need a different analysis.

## Does training stay the same?

The [two-rank CPU rehearsal](ddp.py) uses the trainer's DDP accumulation, global loss normalization, clipping and AdamW with a generated fixture. Each global step uses eight rows of 256 positions including 1,536 ordinary positions overall. One rank has 16 linked answer targets and the other has none. Both ranks accumulate three rows locally and synchronize the fourth. Four 64-position segments per row are grouped in pairs, which exercises nested replay.

We compared a hierarchical masked decoder and a flat causal decoder, each for two updates under CPU BF16 autocast. The inputs, loss metrics, accumulated gradients after each row, clipping norm, synchronized clipped gradients, model and AdamW fingerprints all matched between native and treatment. Two full invocations produced the same receipt. Each update prepared eight sets of shortlists, one per row. There were 32 original segment visits and 48 replay visits. That ratio depends on checkpoint early stopping. A blanket assumption of two or three complete visits would miss it. The cumulative 2,048 bytes represent eight successive row payloads across the update and both ranks.

The [independent scalar oracle](tests/test_causality.py) checks all 16 ranks, including ties across the shortlist cutoff, pair-hash collisions, repeated features, fallback order and future changes at a tile cut. [Gradient checks](tests/test_runtime.py) also cover deterministic state loops, a gated persistent carry, partial final segments and scopes that fail or end before backward.

## Measured selector cost

Across 26 cells per run, the two processes each checked 2,916,352 ordered entries with **zero differences**. That total includes the same stream evaluated at different cuts and visit counts. A check of one 524,288-position row covers 262,144 entries, through the last query. Mixed and repeated inputs produced different shortlist digests. Neither input represents a natural document.

| Positions per cut | Visits | Cells | Median ratio A | Median ratio B | Saved path faster, A and B |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2 | 10 | 0.343 | 0.340 | 40/40 each |
| 4,096 | 2 | 10 | 0.413 | 0.407 | 40/40 each |
| 4,096 | 3 | 6 | 0.284 | 0.281 | 24/24 each |

Each ratio is the median across cells of the median paired saved/native CPU process time within a cell. All 208 paired comparisons favored preparation, including its cost. In the 524,288-position mixed case with 4,096-position cuts and two visits, median CPU time fell from 3,559 to 1,422 ms in run A and 3,487 to 1,363 ms in run B. See [all cells](TIMINGS.md). The three-visit grid covers lengths above 65,536 only. The additional sweep models a possible recomputation cost. It does not reproduce a particular autograd trace.

The runs used a shared CPU host, with other work on the machine. The timings exclude model execution. A smaller lookup cost does not establish a faster complete optimizer step or any H100 benefit. The 524,288-position input exercises the selector in isolation. It does not test retrieval quality, model capacity, or long-context task performance.

## What fits in memory

On a 524,288-position row, saving 16 signed 16-bit page ranks per 32 positions takes 524,288 bytes. Preparation stages a 2 MiB dense raw-ID buffer and updates a 6 MiB posting table per tile. Both are transient. Decoding one 4,096-position cut to int64 produces 16 KiB of indices. Other temporaries, operator workspaces, model activations, raw model archives and differentiable K/V are additional.

The native flat schedule would retain 127 nonempty 6 MiB input posting tables at a 4,096-position cut, or 762 MiB. For grouping by 16 segments, a structural upper count is seven nonempty outer starts and fifteen within the currently rebuilt group, or 132 MiB. The corresponding group example for 2,048-position cuts is 180 MiB. These are [tensor payload counts](cost.py) for this part of checkpointing. The actual lifetimes depend on recomputation. The figures do not predict peak allocated or reserved memory.

## Verification and reproduction

Use Python from `experiments/icml2027`. The published [timings](TIMINGS.md) are backed by ten [raw measurement files](timings.sha256). The standard-library checker verifies the DDP and timing commitments, recomputes the traffic counts, checks cross-cut and cross-process agreement and regenerates both the per-cell numbers and the summary.

```sh
python -S -m route_replay.review
python -S -m route_replay.review --table
```

For independent CPU reproduction use the pinned research environment. `OUT` must be a new owner-only directory outside the repository. Start one fresh process per stream length per repetition. Do not compare timing files byte for byte. Reconcile the observed checksums before comparing their timings.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -m pytest --import-mode=importlib -q route_replay/tests
python -m route_replay.ddp --out "$OUT/ddp.json"
cmp "$OUT/ddp.json" route_replay/ddp.json
for trial in a b
do
  for n in 16384 65536 131072 262144 524288
  do
    python -m route_replay.benchmark --length "$n" --out "$OUT/rr-bench-$trial-$n.json"
  done
done
python -S - "$OUT" <<'PY'
import json
from pathlib import Path
import sys
from route_replay import review as r

p = Path(sys.argv[1])
v = r.distributed(json.loads((p / "ddp.json").read_bytes()))
for length in r.cost.WIDTHS:
    for label in ("a", "b"):
        name = f"rr-bench-{label}-{length}.json"
        def observations(folder):
            return r.run(json.loads((folder / name).read_bytes()), length, v)[1]
        if observations(p) != observations(r.HERE / "timings"):
            raise ValueError("different shortlist observations")
print(json.dumps(r.aggregate(r.all_runs(p, v)), indent=2))
PY
```

Before any use in a new training release, compare the integrated update against the native one on an authorized worker, including gradients, memory peaks, synchronized wall time, and restart. The screened releases and the original long-context pilot remain unchanged.
