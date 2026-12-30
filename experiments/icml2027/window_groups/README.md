# S35 grouped tiles

This opt-in attention experiment changes the packing of the same 128-query tiles and their backward graph. It leaves the frozen screen, its continuation, parameter tensors and registration untouched. No training or profiling entry point is included.

```python
from window_groups.attention import banded, exact

y = banded(q, keys_with_history, values_with_history, window, tile, group=4)
y, cache = exact(q, new_k, new_v, past, config, group=4)
```

Only the window control may use the private `exact` binding. The native wrapper owns the last `window - 1` clean K/V positions. Appends whose total length fits the window use the original short attention. On longer calls the absolute mask allows a key exactly when its distance behind the current query belongs to [0, window). A shared overlapping K/V view is split into disjoint tile indices. The split gradients rejoin before the original unfold overlap reduction. This avoids a separate backward slice into a full expanded view for each group. Backend reduction order and numeric parity still require measurement.

## Predicted geometry

For the original 16K shape there are four rows per rank, ten query heads, two KV heads of width 64, and 128 tiles with 1,151 keys each. Across eight ranks each update contains 28 forward, 22 recomputed and 28 backward layers. The rectangular attention arithmetic remains 185,381,525,913,600 matrix FLOPs per update under the training tracer convention.

| Tiles per call | Calls per layer per rank | Fused calls per update | Packed QKV per call in MiB | One hypothetical FP32 score tensor in MiB |
|---|---|---|---|---|
| 2 | 64 | 39,936 | 5.746 | 44.961 |
| 4 | 32 | 19,968 | 11.492 | 89.922 |
| 8 | 16 | 9,984 | 22.984 | 179.844 |
| 16 | 8 | 4,992 | 45.969 | 359.688 |

The grouped CUDA path requires BF16 and requests cuDNN alone. An unavailable fused path must fail. Calls are limited to 16 tiles, 2²⁷ score elements and 16,384 new positions per append. The packed QKV payload across a layer is capped at 512 MiB. CPU reference tests use smaller limits. These guards bound logical shapes. Actual peak allocation depends on backend workspace, alignment, graph lifetimes and allocator reuse.

* **Forward.** The padded QKV tensors represent 113.998 MiB per rank. Packing across the batch and tile axes can copy the full 80 MiB Q and 143.875 MiB each of K and V per layer. The explicit Boolean masks cover 71.938 MiB over all calls. Materialized output chunks and their final concatenation each represent 80 MiB.
* **Saved tensors.** Counting compact BF16 QKV, output, one BF16 bias per row and tile, and FP32 log normalizers gives 594.125 MiB per retained layer, or 3,564.75 MiB for the first six layers. Head expansion would raise the bias alone to 1,438.75 MiB or combined K/V to 1,438.75 MiB. Backend layouts and actual saving behavior need inspection.
* **Backward.** Compact gradient contributions arriving at the three splits total 367.75 MiB per rank. They can wait for every group to finish. The largest single concatenation is another 143.875 MiB before overlap reduction. A recomputed layer can also have live forward state. These quantities have overlapping lifetimes and exclude other layers, model state and backend scratch.

## Validation

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -S -m window_groups.geometry
python -B -S -m unittest window_groups.tests.test_geometry
python -B -m pytest -q -p no:cacheprovider experiments/icml2027/window_groups/tests
```

A subsequent synthetic BF16 profile should first compare frozen packing with split group 2, then compare groups 4 and 8 with split group 2. Try 16 only with measured headroom. Keep tensors, masks, loss, checkpoint policy and backend matched. Check outputs, all gradients near group boundaries, dispatch counts and selected backend before synchronized timings. Track forward saves and backward allocation separately. Any mismatch, fallback or loss of headroom blocks adoption. End-to-end speed remains unknown.
