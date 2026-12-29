# Selective archive gradient experiment

**Decision.** Keep native execution as the default. When measured full-model
headroom is insufficient, the selective reduction merits a small, independently
reviewed operator comparison against native and grouped. It traded some of the
grouped memory benefit for smaller CPU time overhead at 16 cuts. At 128 cuts it
matched grouped's peak in the synthetic projection control. No CUDA results,
model speedups, corpus measurements or deployment changes follow from this
CPU experiment.

## Question and scope

The [65K operator experiment](../long_probe/README.md) compares one recent
and two earlier pages per block. A repeated page must collect every gradient
in the right order. The [first sparse trial](../long_audit/sparse_trial.py)
used a compact variable-size table for each read. Its grouped variant defers
multiple visits to a chunk until all read adjoints arrive. That design can
avoid repeated full-prefix gradients but does additional sorting, indexing
and merging. This investigation asks whether grouping only large chunks
offers a better time and space tradeoff and which storage savings survive
when K/V pages come from a projection.

All proposals were explored on synthetic cases. The eight-cut threshold was
chosen after observing the baseline and fixed-shape pilots. It has no status
as a tuned optimum. None of this code enters a training worker, registered
arm, benchmark, inference path or model checkpoint.

## Variants

* [Selective](selective.py) follows the original binary append order. Each
  chunk smaller than eight initial cuts keeps its native dense reduction.
  Larger chunks use the original grouped implementation with the same
  descending sizes, alias lifetimes, repeated-index scatter and reverse
  read order. Crossing that boundary routes one dense cotangent back into
  the smaller native subtree. Old and recent reads merge with the original
  elementwise selection. Keys are chosen before this operation.
* [Compact](archive.py) keeps all native gathers and reductions. It copies
  the gradient of a single cut only when its backing allocation is larger
  than the requested region. This controls for a storage-lifetime artifact
  in leaf-only experiments.
* **Static** assigns every ID a sorted run and reduces its repeated
  contributions once, in original query order. Each chunk receives a
  fixed-size uncoalesced sparse record with off-chunk values zeroed.
  At the end of the chunk's lifetime its aliases combine the later merge
  gradient first and then visits in reverse order. Dense scratch is locally
  owned. No incoming gradient is mutated. The sparse records are internal
  to the first-order graph. No sparse derivative reaches the model.
* **Padded** adds a constant negative-zero page to each read-only view.
  Reads from other chunks land on that page. A sum then preserves the sign
  of valid zeros. Global misses are explicitly zeroed. Chunks can share a
  fixed payload in backward because off-chunk adjoints go to a discarded
  constant. Static and padded avoid explicit variable-size unique, nonzero
  and coalescing calls. They still sort fixed-size indices and use scatter
  reductions. Neither has been shown free of internal synchronization.
* **Select** is a negative control with native gradient compaction and a flat
  `index_select` instead of batched advanced indexing. Every output matched
  but its default BF16 backward changed **86,323 gradient values on eight of
  nine fixtures**, with maximum absolute difference 4 on the hot-page case.
  It is ineligible even where it was faster.

The prototypes cover one differentiable full-history local archive on CPU,
one fetch per append, without eviction, side effects or higher derivatives.
Only the K and V banks change in the model probes. The native clean
projection, routing, copy IDs, exact-page exclusion, recurrent state,
gate-history archive, labels and teacher inputs stay fixed. No variant
addresses the separate [subtraction precision issue](../joint_adjoint/README.md).
Fan-out aliases share data. Their Python metadata and checkpoint references
can still grow quadratically with cut count.

## Measured operator behavior

[check.json](check.json) compares all 26,017,792 output and K/V derivative
values per method, including sign bits. Original, grouped, selective, compact,
static and padded agreed exactly. A separate FP64 index-add oracle checks
two payload coordinates. Native BF16 accumulation can differ from FP64.
The first eight cases reuse the grid's shapes except for a reduced head
width to bound CPU memory. Reducing the width also changes the random stream
consumption. Each paired comparison uses exactly the same rows, page IDs
and upstream derivatives. The final 8K case retains two full 64-wide heads.

[time.json](time.json) reports one CPU thread with a warmup per method,
followed by seven repetitions with rotating method order. The table shows
median forward plus backward thread time. Ratios below one are faster. Wall
intervals are included in the JSON and vary with shared-host scheduling.
Sampling, numerical checks, storage instrumentation, all model layers and
optimizer updates are outside the timed intervals.

| Case | Cuts | Head width | Native ms | Grouped / native | Selective / native | Compact / native | Static / native | Padded / native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Batched | 1 | 32 | 6.26 | 1.12 | 0.99 | 1.00 | 1.38 | 1.50 |
| No pages | 4 | 8 | 10.36 | 0.63 | 0.99 | 1.03 | 1.19 | 1.23 |
| Repeated | 4 | 8 | 10.18 | 1.17 | 1.00 | 1.05 | 1.23 | 1.24 |
| Prior | 7 | 4 | 14.70 | 1.39 | 1.08 | 1.04 | 1.19 | 1.16 |
| Shared | 16 | 4 | 23.62 | 1.40 | 1.12 | 1.05 | 1.16 | 1.11 |
| Hot page | 16 | 4 | 23.72 | 1.16 | 1.06 | 1.05 | 1.11 | 1.06 |
| Wide | 16 | 2 | 24.03 | 1.39 | 1.11 | 1.05 | 1.18 | 1.11 |
| Nested replay | 64 | 4 | 168.18 | 1.51 | 1.40 | 1.07 | 1.35 | 1.83 |
| Full head | 8 | 64 | 28.25 | 1.14 | 1.04 | 1.02 | 1.02 | 0.99 |

The short cases leave the selective archive on native reduction until the
threshold is reached. For the 16-cut shared, hot-page and wider examples,
selective took 80%, 91% and 80% of grouped thread time respectively. It
was still 6–12% slower than native. The nested replay penalty is substantial.
A fixed-size shape or reduced allocation count alone is weak evidence for
performance on another device.

## Why the source of the gradients matters

[storage.json](storage.json) counts new backing allocations visible at the
Python dispatch boundary using the original [payload observer](../long_audit/sparse_cost.py).
The observer excludes inputs, requested outputs, saved forward tensors and
supplied derivatives. Its peak includes simultaneously live observed tensors,
with independent sparse indices and values. It cannot measure allocator
reservation, CUDA workspaces, memory traffic or process peak. Dispatch itself
can alter the allocation pattern. The last column in each group below is
cumulative visible allocation. All numbers use MiB.

The independent-leaf fixture has one head and one channel. In a second
[projection fixture](projection.py) a single synthetic BF16 write projection
output has one head and two channels. The model's real split, RMS, rotary
and page reshaping produce sibling nonleaf K/V views. Backward now goes all
the way into their shared source. Compare methods within each fixture.

| Method | 16 leaf peak | 16 leaf cumulative | 128 leaf peak | 128 leaf cumulative |
|---|---:|---:|---:|---:|
| Native | 0.777 | 7.297 | 9.027 | 403.050 |
| Grouped | 0.390 | 3.956 | 2.903 | 42.206 |
| Selective | 0.652 | 4.750 | 5.222 | 53.174 |
| Compact | 0.457 | 7.422 | 3.520 | 404.050 |
| Static | 0.727 | 4.078 | 5.758 | 47.010 |
| Padded | 0.727 | 3.817 | 5.758 | 40.446 |

| Method | 16 projection peak | 16 projection cumulative | 128 projection peak | 128 projection cumulative |
|---|---:|---:|---:|---:|
| Native | 0.914 | 23.094 | 7.039 | 874.097 |
| Grouped | 0.685 | 14.132 | 5.209 | 127.804 |
| Selective | 0.727 | 17.414 | 5.209 | 161.073 |
| Compact | 0.914 | 23.344 | 7.039 | 876.097 |
| Static | 1.359 | 14.602 | 10.766 | 138.533 |
| Padded | 1.360 | 14.068 | 10.766 | 125.454 |

In a separate unobserved check, 16-cut native leaf gradients held three
times their logical size in storage. At 64 cuts they held four times the
payload. A narrow gradient can keep an entire historical allocation alive.
Compaction eliminated this tail in all nine standalone checks. Its apparent
peak advantage disappeared completely on the projection fixture. A released
model may consume K and V through both the archive and the memory scan.
Only the archive-side contribution to the projection output is measured
here. The actual projection matmul, scan and parameter gradients remain
outside the storage trace.

Padded had the smallest cumulative allocation for the 128-cut projection
but both fixed-shape variants raised peak allocation above native. They also
pay the same slot cost for hot, empty and ordinary pages. The grouped
variable-size records shrink when many queries reuse the same destination.
These measurements rule out using fewer temporary bytes as a sufficient
criterion for switching the training path.

## Work and bounds

Let `C` be the number of equal cuts, a power of two, with no imported
prefix. Binary appends expose `1 + C log₂(C)/2` cumulative chunk visits
per archive. Only chunks at least eight cuts wide use the selective sparse
read. For `C ≥ 8` this gives `1 + C log₂(C/8)/2` sparse chunk visits.
The large-to-large merge count falls from `C−1` to `C/8−1`. Each remaining
recent dense tail has exactly `i mod 8` cuts after append `i`.
These are algorithmic counts. Individual kernels can do additional work.

| Cuts | All chunk visits | Selective sparse visits | All grouped merges | Selective sparse merges |
|---:|---:|---:|---:|---:|
| 16 | 33 | 9 | 15 | 1 |
| 64 | 193 | 97 | 63 | 7 |
| 128 | 449 | 257 | 127 | 15 |

Consider only the explicit full table zero buffers in gather backward plus
the sparse-to-dense conversion at the eight-cut boundary. Native scatter
uses `C(C+1)/2` cut equivalents. For `C ≥ 8`, selective spends `3.5C`
on the tail plus `C` to return a dense derivative from each eight-cut block.
With one 4,096-position row, two K/V heads of width 64 and BF16, one cut's
K and V occupy 2 MiB. The count for 16 cuts changes from 272 to 144 MiB.
For 128 cuts it changes from 16.125 to 1.125 GiB. Four K/V heads double
these selected terms. This arithmetic excludes masks, sparse records,
index work, repeated reads of intermediate aggregations, allocation peaks,
recomputation and other model operations. In particular it is insufficient
to claim linear scaling, end-to-end memory savings or measured bandwidth.

The selective implementation inherits the existing dynamic unique,
coalescing and sparse indexing for its older prefix. It preserves the full
alias lifetime of large chunks. With 128 regular cuts the K and V archives
retain 8,832 total pre-cut tensor references across replay inputs, compared
with 9,472 for grouped and 896 for native. The quadratic metadata term
persists. Static and padded have the grouped reference count and allocate
a fixed slot per visit, even for misses.

## Model checks and next decision

[model.json](model.json) uses the synthetic single-rank
[restart harness](../joint_adjoint/model.py). A native first step supplies
nonempty AdamW moments. Restore it and compare the next update to an
uninterrupted native reference. Compare loss components, all model gradients
before and after clipping, norm, parameters, optimizer moments, RNG, route
choices, latent draws, mass samples and a separately traced pair. The six-cut
fixtures cover additive lexical retrieval, gated deterministic refinement
and indexed latent refinement with a detached synthetic target. Selective
stays on dense chunks in those short fixtures. The 17-cut additive test
uses an outer checkpoint group of 16 and crosses both the grouping boundary
and the eight-cut archive threshold. Additional operator tests cover imported
and ragged prefixes, repeated IDs, invalid addresses, signed zeros, zero
upstream, tied writes and independent double-precision gradient checks.

All four proposed variants matched the corresponding clean native reference
over 747,743 tensor elements per variant across the four model cases. The
same number matched independently traced native execution. The trace itself
changed some low bits in both gated cases. The largest absolute discrepancy
was 1.12e−8 in the indexed update's final state. Both additive cases also
matched clean versus traced bitwise. The gated discrepancies were identical
under native and experimental archives and within the harness tolerance.

A future device experiment would first need native repeatability and
bitwise paired checks for a repeated, an empty, an uneven and a randomly
selected prefix, including a nonleaf projection and a nested replay.
Then repeat the full-size two- and four-head 65K archive timing grid
with the real narrow-view lifetime and the projection control. Record
cumulative and peak memory separately. A failed numerical comparison,
an OOM or a larger peak than native ends the proposed memory investigation
for that workload. A faster grouped variant remains a tradeoff if native
still wins. Compare complete restored model steps and allocation headroom
before considering any training integration. No dispatch or approval
mechanism is provided.

## Reproduction

Use an integrated checkout with `joint_adjoint`, `long_audit`,
`long_probe` and `confirmation_training`. Each command is synthetic and
runs on a single CPU thread. A separate process per task bounds live storage.
The model probes temporarily replace one module-local archive lookup in
a disposable process. Never share that interpreter with a training service.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  experiments/icml2027/fixed_adjoint/tests
python -B -m fixed_adjoint.probe check
python -B -m fixed_adjoint.probe time
python -B -m fixed_adjoint.probe storage
python -B -m fixed_adjoint.probe model
```
