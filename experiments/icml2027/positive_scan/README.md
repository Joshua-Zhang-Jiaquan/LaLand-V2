# Positive range exclusion for sparse memory

**Keep the registered training path unchanged.** The CPU prototype fixes the sign of all 1,280 failing query masses in the opposed-key gated fixtures. It preserves the derivative of each omitted page's forget factor. The largest absolute error in the final mixed read is 5.03e−7 for both implementations. The evidence supports a more reliable numerical reference. It does not demonstrate a language-model improvement, accelerator speedup or long-stage training fit.

All results use artificial inputs. There is no corpus, checkpoint, scheduler, GPU kernel, training integration or authorization to run an experiment here.

## Operator

A clean 16-token page supplies a feature-by-value matrix including the mass column. Call this matrix `X[j]`, the diagonal forget factor `F[j]`, the write factor `W[j]`, and the weighted write `A[j] = W[j] * X[j]`. Missing factors are one. The history evolves as

```text
S[0] = 0
S[j+1] = F[j] * S[j] + A[j]
```

The [frozen surviving correction](../architecture/memory.py) subtracts the transported writes of the selected older pages from the state already excluding the latest write. Cancellation can erase a small true background. The earlier [positive suffix](../suffix_replay/README.md) handles only selections inside its window.

Here each complete aligned power-of-two interval stores one transition. For left interval `(a,x)` followed by right interval `(b,y)`, composition yields `(b*a, y+b*x)`. [The planner](plan.py) splits the prefix at the exact pages. It covers each intervening range with disjoint maximal aligned intervals in time order. At an exact page it applies `(F[j],0)`. A padding edge applies `(1,0)`. The same write never enters the background twice, and an omitted write never enters at all. Positive applies to the **mass** and gate factors. Value columns can be signed.

[The operator](scan.py) builds the complete dyadic nodes once per input table. A read at boundary `p` consumes only transitions wholly inside `[0,p)`, even when the planner processes many different lengths together. The tables can contain future pages for later queries. Earlier outputs and gradients are isolated for valid finite inputs. The design builds no query-by-page mask or full query-by-node matrix array.

```python
from positive_scan import scan

result = scan(per, pos, chosen, forget=f, write=w, tile=8)
state, read_ids, background_tokens = result
```

* CPU FP32 `per` has shape `[B,P,H,2D,D+1]`. The last column is nonnegative. Synthetic small feature counts also work. Pass each enabled diagonal factor as `[B,P,H,2D,1]` in [0, 1]. The caller can retain gradients through `architecture.memory.PageGates`.
* CPU int64 `pos` gives exclusive prefix lengths in pages, shared `[Q]` or row-specific `[B,Q]`. Boundaries may be unsorted, repeated, zero or equal to P. `chosen` is omitted or has shape `[B,Q,K]` with K in 0, 1 or 2. The model convention uses −1 padding and page zero is valid. With `one_based=True`, zero is padding and real input IDs start at one.
* `recent=True` automatically adds page p−1 when p is positive. Empty nominations then exclude only that page. With `recent=False` the caller can omit no pages or name the latest page explicitly. Future IDs and repeated real IDs, including an explicitly named automatic latest page, raise an error. Repeated padding is valid.
* Returned IDs have shape `[B,Q,3]` with the latest slot first, then the original nomination order. Outputs always use zero-based IDs and −1 padding. Only the internal interval split sorts exact IDs. Each selected page removes 16 from the background token count. Empty backgrounds produce zero matrices with zero gradients, including for learned decay. The caller retains the usual exact K/V read and copy head.

## First-order derivatives

The reverse pass uses one fresh dense node-adjoint table and `index_add_` to accumulate repeated visits across queries. It never mutates caller tensors, retained nodes or incoming gradients. A gated tile replays its short transition paths, saves only that tile's preceding states and then walks backward. For output derivative `g`, the local write receives `g`, the factor receives the value-axis sum of `g * preceding_state`, and the preceding state receives `g * factor`. An excluded write uses the constant zero sentinel and receives no gradient. The corresponding factor remains live. The implementation needs no inverse decay.

After all reads, a single descent combines direct uses and ancestor derivatives. For parent `(b*a, y+b*x)` with derivatives `(h,g)`, the increments are

```text
dy += g                 dx += b*g
da += b*h               db += a*h + sum_value(g*x)
```

Unweighted leaf derivatives follow from the product rule. Additive and write-only reads discard the tree after forward because the query derivative needs no preceding states. The custom adjoint supports first derivatives only. Tiling can change FP32 accumulation order.

## Numerical evidence

[The audit](audit.py) reuses only the synthetic workloads and independent FP64 definitions from [numerics](../numerics/exclusion.py). The reference omits each exact write during explicit chronological replay and preserves every decay. It separately reconstructs the attention read with 48 historical and 32 local slots. Keys, values and queries are BF16-quantized, then differentiated in FP32 against FP64. The audit checks exact bank order, unchanged counts, no future gradients and zero omitted-write gradients in the tree background. The first five groups use the [long-probe](../long_probe/checks.py) seeds `130127 + 257 * case + rank` for ranks 0 through 7. These correction inputs have 4 or 64 historical pages, regardless of the wider qualification's context length.

[The 47 comparisons](numerical.json) cover 160 query vectors and 128 mass features per fixture. Each row below gives maxima. Mass error is pointwise relative to the FP64 query mass before any clamp. K/V error is relative L2 of the concatenated derivatives of the mean state. The state probe is the worst per-input relative L2 over K, V and enabled post-sigmoid gate factors for a fixed random linear probe.

| Synthetic condition | Mass error, native → tree | K/V error, native → tree | State probe, native → tree |
|---|---:|---:|---:|
| Initial additive | 5.26e−7 → 5.64e−7 | 1.86e−7 → 1.86e−7 | 2.17e−7 → 2.17e−7 |
| Initial gated | 5.33e−7 → 6.42e−7 | 1.90e−7 → 1.91e−7 | 2.25e−7 → 2.47e−7 |
| Sustained strong decay | 6.26e−7 → 6.88e−7 | 2.33e−7 → 2.04e−7 | 7.87e−7 → 2.37e−7 |
| High write contrast | 4.69e−4 → 6.33e−7 | 1.46e−3 → 1.96e−7 | 4.31e−3 → 2.25e−7 |
| Opposed keys, gated | 2.27 → 6.39e−7 | 8.12e−4 → 2.84e−6 | 7.99e−3 → 1.00e−6 |
| Opposed keys, additive | 3.85e−4 → 3.29e−7 | 1.53e−6 → 1.53e−6 | 3.20e−7 → 3.18e−7 |
| Opposed keys, remote gated | 8.09e−3 → 9.22e−7 | 7.73e−5 → 2.02e−6 | 6.73e−4 → 2.65e−7 |

The last two rows use seed 341. The remote case moves both high-write pages to ages 9 and 31. The JSON also includes forget-only and write-only controls. All tree masses were positive in these cases. Worst mixed-read gradient relative L2 was 5.46e−7 native and 4.12e−7 tree, including query derivatives. The exact arm dominated the particularly difficult example. The registered S17 additive path and its anchored variants differ from the gated stress case. Benign additive mass error increased slightly with the new summation order.

[A separate depth check](depth.json) uses 4,096 synthetic 2 × 3 matrices, equivalent in page count to 65,536 positions. It evaluates one final boundary and ages 1, 31 and 1,441. An independent FP64 sum uses explicit suffix products. The largest relative mass error was 6.36e−7 and the worst input-gradient relative L2 was 8.73e−7. This is a narrow operator check. A signed counterexample in the same file produces numerator 0 instead of 2 with the correct denominator 4. Exact exclusion describes membership in real arithmetic. FP32 still rounds, tiny products can underflow and poorly conditioned signed columns can lose accuracy.

## Work and storage

Write P for pages per row, Q for prefix queries, M for `H × 2D × (D+1)` FP32 values and G for `H × 2D` factors. There are `N = 1 + B × (2P − popcount(P))` tree nodes including a constant identity. Each path has at most `5 × bit_length(P) + 3` transitions. The first surviving range starts at zero, each of at most two remaining ranges has two partial ends, and three excluded leaves may contribute decay. Matrix work is O(B(P + Q log P)). Additional metadata is O(BQ log P). This design does not establish a strictly linear end-to-end scan.

[Shape-only accounting](cost.json) assumes one row, D=64, regular boundaries every two pages, tile width 8 and uniformly sampled older pages without replacement. Initial empty slots are padded. Nearest-page controls and four-head transfer shapes are also in the file. The matrix and factor node arrays occupy `4N(M + G)` bytes with forgetting, or `4NM` without it. Gated backward retains those arrays and allocates an equal-sized node adjoint. Additive backward can free the tree before creating its adjoint. Write gradients also need an alias of the input matrices and write factors.

| Tokens | Policy | K/V heads | Node arrays MiB | Stored index MiB | Tiled prior states MiB, bound | Forward / backward GFLOP |
|---|---|---:|---:|---:|---:|---:|
| 16,384 | Additive | 2 | 130 | 0.15 | 0 | 0.182 / 0.199 |
| 16,384 | Both gates | 2 | 132 | 0.17 | 13.71 | 0.432 / 1.278 |
| 65,536 | Additive | 2 | 520 | 0.76 | 0 | 0.899 / 0.967 |
| 65,536 | Both gates | 2 | 528 | 0.86 | 16.76 | 2.072 / 6.148 |
| 524,288 | Additive | 2 | 4,160 | 7.99 | 0 | 9.253 / 9.799 |
| 524,288 | Both gates | 2 | 4,224 | 8.74 | 21.33 | 20.696 / 61.544 |
| 524,288 | Both gates | 4 | 8,448 | 8.74 | 42.66 | 41.393 / 123.087 |

[The formulas](cost.py) charge padded lanes and count each add or multiply once. Each value reduction costs D additions across D+1 inputs. The gated reverse count includes replay. The replay bound covers the cloned per-step tile states. These figures exclude temporary reductions, validation, index construction arithmetic, allocation overhead, model activations, exact attention, optimizer state and hardware workspaces. For example the current eager leaf weight reduction can temporarily allocate another `B × P × M` FP32 values. Input, output and alias sizes appear separately in the JSON. No column is an allocator peak.

[CPU measurements](timing.json) cover single-row bank assembly including K/V contractions, selected token gathers, validation, tree planning and first-order gradients. The native comparator uses its original scan and surviving subtraction. The two paths use the same synthetic inputs, boundary IDs and linear state probe plus exact-bank loss. The baseline also produces its usual full-prefix states. The tree returns only the excluded background. A real integration still needs the original full-prefix context for query planning. Each entry is median process CPU time over five alternating repetitions after one warmup. The process ran on one shared, low-priority CPU thread. Small timing differences are noisy.

| Pages | D | Policy | Native ms | Tree ms | Tree / native |
|---:|---:|---|---:|---:|---:|
| 32 | 8 | Additive | 1.640 | 1.872 | 1.14 |
| 32 | 8 | Both gates | 2.209 | 3.218 | 1.46 |
| 128 | 8 | Additive | 3.776 | 5.286 | 1.40 |
| 128 | 8 | Both gates | 5.001 | 11.077 | 2.22 |
| 64 | 64 | Additive | 10.116 | 9.960 | 0.98 |
| 64 | 64 | Both gates | 16.340 | 18.054 | 1.10 |

The implementation constructs one tree per call. Rebuilding a growing prefix for every streaming cut would reintroduce quadratic work. An online design would need immutable completed nodes shared across cuts, new nodes only for completed dyadic intervals and cross-cut gradient accounting. Before contemplating that change, a lower-risk next experiment would compare a tile of grouped background reads against this reference, including repeated IDs, replay, memory traffic, cancellation incidence and the extra full-state planning cost. A guard based only on nonpositive masses misses the high-contrast case.

## Reproduction

Use the checkout containing this package and the frozen dependencies from integration `6405d27`. The tests include all active gate policies, learned gate parameter derivatives, repeated and empty queries, padding, duplicate rejection, strict prefix changes, zero-gradient probes and saved tensor shapes. The final four commands write JSON to standard output only.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
nice -n 15 python -B -m unittest discover -s experiments/icml2027/positive_scan/tests
nice -n 15 python -B -m positive_scan.audit
nice -n 15 python -B -m positive_scan.depth
nice -n 15 python -B -m positive_scan.cost
nice -n 15 python -B -m positive_scan.timing
```
