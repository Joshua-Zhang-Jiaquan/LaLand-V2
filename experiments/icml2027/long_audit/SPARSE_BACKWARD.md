# Sparse derivatives for a differentiable K/V archive

These are isolated CPU prototypes. The current trainer and models continue to use the original archive. No run selects either prototype.

## Mechanism

Both variants reuse the original `Pages.fetch` forward and the original binary chunk boundaries. The histories are immutable. Only the intermediate K/V gradient representation changes. Each newly written cut receives an ordinary dense gradient before its projection is differentiated.

* **SparsePages** groups requests by the pair of batch row and absolute page. It scatters upstream gradients into a fresh compact tensor, preserving the order of repeated requests within that read. The result uses sorted sparse COO coordinates and dense head, token and feature dimensions. A merge splits gradients only for present pages. Independent visitors are combined by PyTorch's sparse addition.
* **GroupedPages** also gives each read and the final merge a separate alias of the same chunk storage. The autograd node receives their gradients together. It accumulates the later merge contribution first, then proceeds through the reads in reverse order in one newly allocated buffer holding the distinct requested pages. Unused aliases materialize no gradients. Unequal cuts can extend the lifetime by adding another alias group.

A preliminary implementation that merely concatenated duplicate COO entries changed the summation order. An adversarial BF16 comparison produced a maximum absolute error of 0.3125. The committed versions first perform the per-read duplicate reduction. Neither variant mutates a supplied gradient or a stored K/V page.

## Measurements

One synthetic row uses two BF16 banks, 256 pages per cut, 16 entries per page and one feature channel. Each cut issues 128 queries. Random queries read a recent page plus two older pages sampled with replacement. In the repeat condition both older reads select page zero when available. The empty condition uses only invalid IDs. This isolates the algorithm from projection and attention cost.

[The trace](sparse_cost.py) reports unique storage backing tensors observed at the Python dispatch boundary during backward. Cumulative counts include every new allocation visible there. Peak counts include simultaneously live observed storage, including retained leaf gradients. Inputs, outputs, saved forward tensors and supplied upstream gradients are excluded. Both sparse coordinates and values count. Internal kernel workspace, Python objects, system allocator reservations and actual device memory transactions are outside this measurement.

| Cuts and access pattern | Variant | Peak MiB | Cumulative MiB | Cumulative BF16 MiB |
|---|---|---:|---:|---:|
| 16 random | Original | 0.777 | 7.297 | 7.297 |
| 16 random | Sparse | 0.348 | 4.201 | 2.318 |
| 16 random | Grouped | 0.390 | 3.956 | 1.675 |
| 128 random | Original | 9.027 | 403.050 | 403.050 |
| 128 random | Sparse | 2.405 | 96.073 | 59.205 |
| 128 random | Grouped | 2.903 | 42.206 | 17.625 |
| 128 repeated | Original | 9.027 | 403.050 | 403.050 |
| 128 repeated | Sparse | 2.015 | 16.370 | 8.023 |
| 128 repeated | Grouped | 2.015 | 18.093 | 8.004 |
| 128 empty | Original | 9.027 | 403.050 | 403.050 |
| 128 empty | Sparse or grouped | 2.000 | 2.989 | 2.000 |

Grouping reduced cumulative visible allocation by 9.55× for 128 random cuts. The simpler sparse version had a lower peak and used less cumulative storage on repeated reads. At four random cuts, the grouped version used 795,654 bytes cumulatively, above the original 573,464 bytes. The toy channel width gives index metadata an unusually large share of allocation. These measurements do not predict production GPU speed or memory.

## Remaining risks

Sparse accumulation can repeatedly copy a growing set of page gradients. Grouping avoids these intermediate additions for one read per chunk and cut. At 128 cuts the sum of input tensor references across all K/V states rises from 896 to 9,472 and the maximum count from 14 to 132. These references share storage, yet they add work for Python and checkpoint flattening. The current grouping can still incur quadratic metadata overhead as cuts grow.

The prototypes use dynamically sized masks and unique operations. These can synchronize the GPU with the host, and CUDA scatter order can differ from CPU. They are first-order training experiments for full differentiable histories on one device. They have no eviction or host-staging support. The frozen logical operation counter also needs separate treatment of sparse additions before comparing scalar costs.

Before considering integration, measure both implementations against the original on the same hardware, inputs, initialization, cut size and teacher path. Compare complete gradients, optimizer updates, peak live bytes, replay, paired development outputs and total step time. Keep the original for short packed segments until there is contrary evidence. A kernel using shared precomputed segment indices or a compact deterministic reduction could reduce dynamic indexing overhead.

## Reproduction

From the repository root use the same environment as the [streamed checks](README.md).

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments/icml2027/long_audit/tests/test_sparse_archive.py
python -m long_audit.sparse_cost
```

The paired tests compare raw K/V reads and all source gradients in FP32 and BF16 with uneven widths, repeated and missing IDs, zero-length requests, imported differentiable prefixes and checkpoint replay. Independent double-precision gradient checks cover both variants. Separate tiny-model comparisons cover mixed plain and linked rows, lexical retrieval, flat AR, persistent indexed AR, latent persistent state, sparse and hybrid controls. They compare all trainable gradients and outputs with strict CPU equality. Two additional checks cross the default outer group boundary after 16 cuts.
