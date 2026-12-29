# Positive exclusion over a bounded suffix

**Keep the existing additive training path unchanged.** A three-page suffix restores positive mass on a deliberately difficult local example. It cannot repair cancellation when either promoted page is older. In the synthetic uniform 248,070-ID stream, 96.98% of 524K queries needed that fallback. The downstream mixed read already had small error on the difficult local example. A wider eager replay increases memory work sharply and rarely extends coverage on several of these traces.

This is a synthetic CPU experiment. It makes no changes to the frozen trainer, architecture, checkpoint format, retrieval rule, recipes or qualification policy. S17 and the S21–S33 anchor variants use additive surviving correction. The forget and write experiments here are controls. These results give no estimate of training incidence, retrieval quality, accuracy change or throughput.

## A positive identity for three pages

At boundary p, page p−1 is automatically exact and two older pages may be promoted. Let A[j] denote the gated write, F[j] the diagonal forget factor, and S[p] the inclusive history through page p−1.

```text
S[j+1] = F[j] · S[j] + A[j]
old[p] = F[p−1] · S[p−1]
```

The [native scan](../architecture/memory.py) already supplies `old[p]` at every even p. When the pair is p−2 and p−3, in either order, the required background is

```text
F[p−1] · F[p−2] · old[p−2].
```

In the additive model this is just the previous block's `old` matrix. In the gated model, `old[p−2]` has already applied the decay from page p−3. Only two further decays are needed. The result excludes exactly the three promoted writes and preserves every decay. It requires one extra carried matrix and, for learned forgetting, two vectors. It neither advances the recurrent state a second time nor reads another page. The history used for planning and all later writes stays native.

[The prototype](suffix.py) also supports even widths W from 4 through 64. It begins from the existing `full` boundary W pages earlier. It replays the W diagonal decays, including promoted positions, and adds each nonpromoted write. Before the first page, padding has zero writes and identity decay. A compact carry holds W/2 boundaries and W writes plus any decay vectors. Partial cuts can be shorter than W.

Only two distinct older IDs with ages in [2,W] activate replacement. Other queries use the unchanged native result. The exact bank, route, count and rank remain fixed. Both branches execute at every query and a tensor condition selects the answer. There is no data-dependent synchronization, search, host copy or second exact-bank read. The gate is a structural condition on the existing IDs, with no labels or future input. The native branch can still lose precision on fallback queries. Replaying a positive suffix cannot correct error already present in its starting state.

## Numerical evidence

[numerical.json](numerical.json) has 30 multi-cut cases. The [reference](../numerics/exclusion.py) uses a direct FP64 recurrence omitting the exact writes. Inputs are BF16-quantized and differentiated in FP32 with respect to keys, values, queries and any active positive gate factors. The reported state derivative is the worst relative L2 across inputs of a common random linear probe. The mixed derivative measures the concatenated gradients of the combined attention read with 48 exact and 32 local slots. All raw masses are measured before the decoder clamp.

| Memory and promoted ages | Width | Maximum relative mass error, native → suffix | Worst state derivative error, native → suffix |
|---|---:|---:|---:|
| Additive, opposed keys at 2 and 3 | 3 | 6.27e−4 → 3.29e−7 | 3.19e−7 → 3.18e−7 |
| Both gates, opposed keys at 2 and 3 | 3 | 2.34 → 6.39e−7 | 2.30e−3 → 7.02e−7 |
| Both gates, high write contrast at 2 and 3 | 3 | 3.23e−4 → 5.64e−7 | 1.56e−3 → 2.20e−7 |
| Both gates, ages 2 and 4 | 3 | 0.818 → 0.818 | 2.41e−3 → 2.41e−3 |
| Both gates, ages 2 and 4 | 4 | 0.818 → 5.68e−7 | 2.41e−3 → 4.52e−7 |
| Both gates, ages 5 and 6 | 4 | 1.47e−3 → 1.47e−3 | 6.78e−4 → 6.78e−4 |
| Both gates, ages 5 and 6 | 8 | 1.47e−3 → 5.76e−7 | 6.78e−4 → 4.34e−7 |

The opposed-key case reverses the native gated mass sign. A width of three restores a positive value near 1.86e−5. On the same case the additive mixed-gradient error changes only from 3.37e−7 to 3.23e−7, and the gated one from 3.71e−7 to 2.59e−7. The exact attention scores dominate this particular mixture. Accurate raw subtraction matters for a correctness claim. The measured fixture does not show a comparable change in the resulting predictions.

[The gradient tests](tests/test_positive_suffix.py) also compare all positions against FP64 on two independent rows with irregular cuts, additive, forget-only, write-only and joint gates, and widths 3, 4, 8 and 16. They check route order, untouched K/V, no influence from a later token, zero gradients for omitted writes, live decay derivatives for those same positions, and byte-identical direct versus nested rematerialization on BF16 K/V. The trial uses no optimizer or training examples.

## How often does the older-page fallback run?

[coverage.json](coverage.json) uses the original [lexical selector](../architecture/lexical.py) on artificial int32 pages in 4,096-position cuts. Each series is a prefix of its own 524,288-position trace. The first two blocks lack a complete pair and are excluded. All remaining pairs were complete. Random rows use three independent seeds, totaling 49,146 queries at 524K. The two deterministic rows use 16,382 queries each. Rows are descriptive stress tests and do not represent natural text distributions.

| Generated stream | Older than width 3 at 16K | 65K | 131K | 262K | 524K | Older than width 64 at 524K |
|---|---:|---:|---:|---:|---:|---:|
| One page repeated | 0% | 0% | 0% | 0% | 0% | 0% |
| Eight consecutive copies of each random page | 1.18% | 5.43% | 9.41% | 14.37% | 19.09% | 18.98% |
| 128 distinct pages in a cycle | 87.65% | 96.92% | 98.46% | 99.23% | 99.62% | 99.62% |
| Uniform 248,070 IDs | 37.39% | 76.16% | 87.91% | 93.95% | 96.98% | 96.79% |
| Uniform 4,096 IDs | 98.24% | 99.56% | 99.78% | 99.89% | 99.94% | 98.13% |

On the 524K uniform large-alphabet trace, 1,486 pairs were local, 1,441 had one older page and 46,219 had two. Every query in the last 256 blocks per seed required fallback. On runs of eight copies only one of the two pages was ever too old. The proportion with an older page is distinct from the proportion that actually loses precision. No activation values enter this coverage measurement.

## Incremental operations and memory

[cost.json](cost.json) uses [shape-only dispatch](cost.py) over the additional suffix branch. These are **logical GPU tensor access envelopes** under the assumptions below. There is no CUDA execution, HBM reading, allocator measurement, or speed claim. The shape rules are checked against ordinary eager CPU dispatch on small inputs.

One steady cut has 4,096 positions, 256 pages and 128 queries. D=64. H is the number of K/V heads, two for 200M and four for 1B. Each FP32 matrix has M = H × 2D × (D+1) elements and a gate vector has G = H × 2D. A three-page carry has M matrix elements plus 2G when forgetting is enabled. An even-width carry has (W + W/2)M elements plus WG when forgetting is enabled.

| H | Memory | W | Carry KiB | Forward FP ops M | Forward selects M | Backward FP ops M | Forward access MiB | Backward access MiB | Backward payload MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Additive | 3 | 65 | 0 | 2.13 | 4.26 | 42.80 | 134.06 | 56.94 |
| 2 | Both gates | 3 | 67 | 4.26 | 2.13 | 17.24 | 92.05 | 252.31 | 108.19 |
| 4 | Additive | 3 | 130 | 0 | 4.26 | 8.52 | 85.58 | 268.13 | 113.88 |
| 4 | Both gates | 3 | 134 | 8.52 | 4.26 | 34.47 | 184.09 | 504.63 | 216.38 |
| 2 | Additive | 4 | 390 | 6.39 | 8.52 | 21.50 | 228.81 | 525.84 | 213.41 |
| 2 | Additive | 16 | 1,560 | 31.95 | 34.08 | 76.41 | 842.07 | 1,877.89 | 731.76 |
| 2 | Additive | 64 | 6,240 | 134.18 | 136.31 | 343.98 | 3,295.11 | 8,017.34 | 3,170.79 |

Here M in the count columns means millions. FP operations count additions, multiplications and reduction input elements. Selects are matrix-element conditional assignments. Integer and boolean mask operations are in the JSON. The three-page additive path has 2,048 mask operations per cut. A shifted concatenation, last-boundary clone and conditional output still move data even without matrix arithmetic.

* Count tensor reads and writes once per logical participating element, including repeat use of broadcast operands. Count a full zero destination and the incoming slice copy for slice and select backward. Treat pure views as metadata only. Sum the backward section and up to one gradient join at each existing graph input. Each join costs one FP32 add plus two reads and one write. The native scan, normalization, bank reads, raw subtraction, data movement outside the new branch and optimizer stay outside the accounting.
* Backward payload sums storage saved by autograd hooks, incoming result and carry gradients, every fresh backward result without reuse and any additional join allocations. Repeated saved views are charged separately. This is a conservative **incremental tensor** upper bound under the stated eager graph. Internal workspace, kernels, fragmentation, cache behavior, Python objects and other live graphs can change hardware memory and transfer requirements. A per-cut number cannot establish that an entire model fits.
* A scenario with three forward executions and one backward per cut models two nested replay levels. The width-three additive traffic bound is 262.46 MiB per 200M cut. With 128 cuts at 524,288 positions it totals 32.81 GiB per row. At 1B the corresponding total is 65.61 GiB. This is cumulative traffic under one assumed replay schedule. The separate packed 4 × 16K 200M shape, conservatively including a differentiable prior, has 683.28 MiB forward accesses, 2,145 MiB backward accesses and 910.26 MiB backward payload. Its actual packed replay schedule differs.

The first hardware target, if warranted later, would be an isolated fused choice of the preceding `old` matrix inside the existing subtraction output. It must handle the cross-cut carry, preserve both adjacent gradient contributions, and demonstrate unchanged fallback and replay. The current eager implementation gives no evidence that such a kernel is profitable. Wider replay and repair of remote cancellation remain separate research questions. An initial review should first establish how often both local coverage and harmful cancellation occur together on permitted training streams.

## Reproduction

Run from a checkout with this package and dependencies from integration revision `7b6fe6e6a3e3f09ec8b3f0ffbe66d359d4fa45a46c7fd33c49c3028ce58adbd7`, including [joint_adjoint](../joint_adjoint/README.md). The scripts use synthetic IDs and activations only. They print JSON to standard output. They never open data or a checkpoint.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q -p no:cacheprovider experiments/icml2027/suffix_replay/tests
python -B -m suffix_replay.numerical
python -B -m suffix_replay.coverage
python -B -m suffix_replay.cost
```
