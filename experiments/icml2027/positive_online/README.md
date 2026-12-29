# Streaming positive exclusion with chunk summaries

A CPU prototype of the [positive tree](../positive_scan/README.md) now supports immutable append and earlier prefix queries. Completing a chunk creates one summary. Later cuts reuse it, including across branches of the same history. A caller supplies K/V views, optional gate factors, causal boundaries and page IDs. This package contains no learned router, training switch, checkpoint reader, job launcher or promotion logic.

**Keep this implementation as a numerical reference.** The gated high-contrast fixture improved substantially. The final mixed attention read changed very little. Exact omission requires extra local contractions, and the full K/V archive still grows with length. Training speed and memory on H100s remain unverified.

## Interface and invariants

```python
from positive_online import Prefix

past = Prefix(chunk=16)
past = past.append(keys, values, forget=forget, write=write)
bank = past.partition(boundaries, selected_older_pages)
next_snapshot = past.append(later_keys, later_values, forget=later_forget, write=later_write)
```

All tensors are on CPU. K and V have shape `[B,P,H,16,D]` and matching BF16 or FP32 dtype. Each optional FP32 factor has shape `[B,P,H,2D,1]` and lies in [0,1]. The batch size, head geometry, gate policy and raw dtype stay fixed across appends. A zero-page first append creates a typed empty history. A prefix borrows caller-owned storage. Keep every raw tensor, view and nested node immutable through its last read and backward. A short view can retain the backing allocation of a larger input.

Boundaries count visible 16-token pages, in shape `[Q]` or `[B,Q]`. A query automatically selects its most recent page unless `recent=False`. Supply up to two distinct older pages of shape `[B,Q,K]`. Use zero-based IDs with −1 for missing, or one-based IDs with 0 for missing and `one_based=True`. Future and duplicate IDs fail. Missing slots produce zeros with the validity mask cleared. Output slots are always most recent, first nominated and second nominated. The caller must append valid block-local slots before applying the original mixed read when history is empty. The exact K/V shape is `[B,Q,H,48,D]`. Coordinates in `bank.ids` are zero-based. `bank.tokens` counts only background tokens.

## Why the background excludes exact writes

At each page, define a transition on earlier state `S` by

```text
S' = F * S + W * X
X  = phi(K)^T @ [V, 1]
```

Here `phi` is the [original positive feature map](../../hl-block200/model.py), absent factors are one and the last column tracks mass. Two consecutive transitions `(a,x)` then `(b,y)` compose as `(b*a, y+b*x)`. Every exact page contributes `(F,0)` to the background. Its forget factor still acts on earlier pages.

1. [Append](prefix.py) borrows immutable split views. Each full chunk forms one leaf. Adjacent equal-size trees merge by binary carry. Existing children keep their identity. No summary is committed for an incomplete tail.
2. A query stops at its own boundary. Consume a whole summary only when it contains no exact page and lies completely in the visible prefix. Otherwise descend until reaching a leaf. Clip that leaf or the tail to the visible extent. The program rejects gaps or overlaps.
3. For each visible local chunk, compute the products of subsequent forget factors before removing the exact writes. Weight retained key features by survival and write factors. One contraction with the corresponding padded values replaces a table of individual page matrices. A fully omitted chunk supplies zero state and its whole visible decay.
4. [The first-order backward](kernel.py) replays a completed leaf or one query from saved raw views and summary references. PyTorch propagates gradients through the parent compositions and accumulates repeated node visits. Empty split views return zero gradients to unused source cuts. This custom backward does not support second derivatives. A raw exact K/V fetch uses the same pages independently of the background. An exact-only loss also returns zero gradients for unread cuts, including all-padding queries.

No selected write is subtracted. The mathematical membership is exact. Finite precision still affects summation order, signed value cancellation and long products. Extreme forgetting can underflow, and a prefix with no eligible writes must have zero background.

## Numerical evidence

The [comparison](numerical.json) uses the 47 synthetic fixtures and FP64 chronological reference from [the earlier audit](../positive_scan/audit.py). Each case has one 64-wide K/V head, BF16-quantized keys, values and queries converted to FP32, and 160 query vectors. The initial, decay, contrast and remote fixtures read 64 pages. The opposed-key fixtures read four. Each query is repeated after appending two future pages. It must yield the same state, with zero future gradients. The original and new paths use the same 48 exact historical and 32 local attention slots.

| Gated case | Maximum mass relative error, native | Online | Relative K/V gradient error, native | Online |
|---|---:|---:|---:|---:|
| High write contrast | 4.69e−4 | 5.88e−7 | 1.46e−3 | 2.00e−7 |
| Opposed keys | 2.27 | 6.39e−7 | 8.12e−4 | 2.84e−6 |
| Remote opposed keys | 8.09e−3 | 1.13e−6 | 7.73e−5 | 2.02e−6 |

Mass error compares the background before clamping with FP64. K/V gradient error is relative L2 for the derivative of mean state. The gated opposed-key cases had 1,280 nonpositive query masses on the native path and zero on the new path. Across all groups the worst online mass error was 1.65e−6. The maximum mixed-read absolute error remained about 5.03e−7 for both paths. In the initial additive case the mass error rose slightly from 5.26e−7 to 5.27e−7. The mixed output, gradient probes for individual gates, and model quality are separate measurements. These fixtures supply no estimate of real-world incidence.

A [narrow depth check](depth.json) used one four-wide head and 4,096 pages in 35 unequal appends. One query excluded the latest write and two others at ages 31 and 1,441. The query used 12 completed summaries and recomputed 45 local pages. Compared with FP64 explicit suffix products, maximum relative mass error was 1.95e−7 and the largest per-input relative gradient error was 1.58e−7. All three exact writes had zero K/V and write gradients and nonzero forget gradients. This is an operator check at reduced width. No 65K document was processed by a trained model.

## Storage and work

For `P` pages and chunk size `C` there are `L = floor(P/C)` completed leaves. The number of live summaries is `2L − popcount(L)`. This includes the root forest and all retained children. In gated mode each summary stores `H × 2D × (D+2)` FP32 values. With additive memory the last dimension is `D+1`. For two 64-wide heads and chunks of 16 pages at a projected 524,288 positions, the 4,095 gated nodes occupy 263.94 MiB. Raw BF16 K/V adds 256 MiB and the two FP32 gate arrays add 64 MiB per row. The earlier full tree would use 4,224 MiB in nodes alone. These two storage figures compare numerical reference implementations. The registered training path uses subtraction and does not keep the full tree.

An ordinary recent-plus-two query touches at most three partial chunks and recontracts at most `3(C−1)` visible pages. Typical visits depend on page placement. Every completed leaf also contracts each of its pages once. For fixed C the matrix work of building summaries is linear in the prefix. Per query the cost includes local reprojection and a logarithmic number of summary compositions. The implementation retains full history and uses Python traversal. The full archive grows with the input.

The tensor inventory excludes temporary views, Python objects, planner records, adjoints, allocator overhead and the surrounding model. A whole-sequence output at 524,288 positions would alone contain 1,040 MiB of background states and 384 MiB of exact BF16 K/V for this example. Streaming short query cuts reduces the live forward output requirement. Saved inputs and repeated backward work must still be measured separately.

The [cost calculation](accounting.py) counts maximal disjoint dyadic nodes by peeling unmatched endpoints from both sides of each interval. A separate test compares these counts to actual references visited by the recursive traversal. It simulates one query every two pages, with automatic recency and up to two others. The two synthetic patterns select either nearest pages or a uniform sample without replacement using seed 44117. Neither distribution describes measured model routing.

The K/V projection ratio divides the number of pages contracted, including local repeats and completed leaves, by the number of pages in a single forward sweep. FLOPs here count only the key-feature by padded-value matrix products, with one multiply and one add per element of the reduction. The counts exclude feature transforms, gating, summary composition, exact attention and backward recomputation. The query reference count assumes one raw input piece per chunk. An append cutting through a chunk can increase the count. A four-head projection at the same head width doubles the tensor payloads and the projection FLOPs.

The [40 shape and access projections](cost.json) cover 16,384 through 524,288 positions. At the longest shape, a chunk of 16 pages keeps about half the summary storage of an eight-page chunk and repeats approximately twice as much projection work under uniform retrieval.

| Pages per chunk | Gated summaries (MiB) | Nearest projection ratio | Uniform projection ratio | Uniform maximum local pages per query | Uniform summary inputs (GiB) | Uniform recontracted K/V (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,055.94 | 2.00× | 5.00× | 9 | 24.85 | 1.00 |
| 8 | 527.94 | 3.00× | 9.98× | 21 | 22.28 | 2.25 |
| 16 | 263.94 | 5.00× | 19.93× | 45 | 19.72 | 4.73 |
| 32 | 131.94 | 9.00× | 39.76× | 93 | 17.16 | 9.69 |

The last two columns count cumulative logical operator inputs for 16,384 queries. They exclude cache effects, intermediate copies and other reads. In the 16-page uniform trace one page is recontracted 112 times and the queries retain 822,528 raw or summary tensor references if all are kept for one backward. A fused implementation should compare eight and 16 pages per chunk with real routing traces and measure repeated accesses, temporary allocations and actual memory traffic.

## Validation and limits

The [tests](tests/test_prefix.py) compare to an independent FP64 chronological recurrence for additive, write-only, forget-only and combined gates. They exercise empty histories, repeated unordered queries, zero gates, multiple batch rows, BF16 gate projections, exact lanes, one-based padding, absent recent pages, malformed inputs, immutable branches and changed future pages. The [resource checks](tests/test_resources.py) compare tensor storage IDs, saved references, the interval calculation, native streamed reads and gradient probes.

The [streamed comparison](stream.py) uses preselected IDs and one K/V head over 64 pages. It times the registered surviving correction with its native archive and the chunked online operator, including appends, bank assembly, a synthetic state and exact-lane objective, and the first backward pass across all cuts. Inputs are BF16-quantized FP32 tensors. Both paths must agree on the exact K/V values, masks and token counts. Their relative state and gradient errors must be below 0.0002 on the timing fixtures before collecting samples. A warmup precedes five alternating measurements. The median total process CPU time can differ from the sum of the forward and backward medians. Python traversal, input checks, thread settings and local hardware affect these timings. A GPU implementation would require separate verification.

The native path produces full states for query planning as part of its scan. Both paths use preselected IDs here. Integrating the new path with a learned router would require computing those full states as well. No router cost or end-to-end model speed is measured. For the native comparator a regression test checks the state carried between cuts. The first harness mistakenly used the per-query states as the carry. The corrected harness uses the final state, matching [the model](../architecture/network.py).

Across the [eight measurements](timing.json), the Python prototype used 2.80–15.75× the native CPU time. For 64-wide heads the range was 2.80–5.21×. The largest relative L2 differences were 1.91e-07 in the background state and 3.73e-07 in an input gradient. These measurements motivate grouping local projections and repeated summary reads before any integration experiment.

| Width | Pages per cut | Policy | Native total (ms) | Online total (ms) | Online / native |
|---:|---:|---|---:|---:|---:|
| 8 | 8 | Additive | 8.227 | 39.715 | 4.83× |
| 8 | 8 | Both gates | 13.080 | 59.315 | 4.53× |
| 8 | 64 | Additive | 2.473 | 33.756 | 13.65× |
| 8 | 64 | Both gates | 3.219 | 50.696 | 15.75× |
| 64 | 8 | Additive | 18.127 | 58.880 | 3.25× |
| 64 | 8 | Both gates | 31.867 | 89.379 | 2.80× |
| 64 | 64 | Additive | 9.673 | 50.434 | 5.21× |
| 64 | 64 | Both gates | 17.708 | 77.862 | 4.40× |

## Reproduce on CPU

Run from the repository root in the same environment as [the positive scan](../positive_scan/README.md). The scripts emit aggregate JSON to standard output. The cost calculation uses the Python standard library. No data directory, model weights or scheduler access is required.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 15 python -B -m unittest discover -s experiments/icml2027/positive_online/tests
nice -n 15 python -B -m positive_online.audit
nice -n 15 python -B experiments/icml2027/positive_online/accounting.py
nice -n 15 python -B -m positive_online.stream narrow
nice -n 15 python -B -m positive_online.stream timing
```
