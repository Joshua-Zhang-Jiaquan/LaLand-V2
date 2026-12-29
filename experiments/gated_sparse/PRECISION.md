# Eight-bit storage and rounding for gated sparse attention

[Implementation](low_precision.py) · [Synthetic measurements](synthetic_precision.json) · [Reproduction](check_low_precision.py) · [CPU tests](test_low_precision.py)

The low-precision prototype uses **signed bytes for the complete reusable attention plan**, including its scales. It emulates reduced precision with BF16 arithmetic. It does not require the original high-precision state during the forward pass. The separate [oracle](reference.py) remains available to measure error.

## What is stored and computed

| Quantity | Representation |
|---|---|
| Keys, values, queries, gates, calibrated scale inputs, outputs | Signed 8-bit values and one signed 8-bit binary exponent per vector |
| Reusable linear state | Separate byte vectors for numerator and mass, with independent exponents |
| Sparse read | Selected keys and values use the same byte format. Exact refers to membership and the softmax formula. Quantization introduces rounding. |
| Router | Byte scores, BF16 pair logits and normalization, byte probability output, integer IDs |
| Prefix combination | Pairwise BF16 composition with byte rounding at each merge by default |
| Query read | By default products and pairwise sums round to the byte grid. Background and exact probabilities have separate scales. |
| Backpropagation | Straight-through rounding, BF16 gradients, optional signed-byte saved activations through `byte_checkpoints()` |
| Nonlinear operations, transient arithmetic | BF16 tensors. PyTorch kernels may use wider internal accumulators or registers. Indices, masks and shape arithmetic keep their native integer types. |

This is a single-head CPU prototype. Rounding an intermediate to the byte grid still uses BF16 working memory. It is not a native eight-bit compute kernel or a conversion of model weights, optimizer state or a running training job. The tests audit operator-visible tensor dtypes and the packed payload. Only the evaluator uses FP64 to compare against the reference. Do not infer throughput or peak memory from packed sizes.

## Stability choices

- Encode log decay in base two so a half-life step has an exactly representable log decay of −1. Merge adjacent intervals in time order. For left and right affine transforms, compose their log decays by addition and their writes as the right write plus the left write scaled by the right decay.
- Apply every decay but skip the writes of selected tokens. This avoids subtracting almost equal states. It requires replay of the committed prefix for a given selection. Integrating the evicted-only archive in [the design](README.md) remains future work.
- Never make all exact-token probabilities share an exponent with a potentially dominant background. Keep the two scales separate. If the remaining mass underflows to zero, use only the exact path. This can lose distant information.
- Packed pair probabilities are rounded and need renormalization before probabilistic use. For deterministic routing, use the returned pair IDs. Count selection changes independently of output error.

## Synthetic evaluation

The 36 cases cover prefix lengths 64, 257, 1,024 and 4,096, three log-decay strengths and seeds 42, 43 and 44. Each uses width 32, eight queries, 32 active tokens and 48 selected prefix tokens. The oracle takes the same BF16 inputs widened to FP64, before eight-bit quantization. Relative error is the L2 norm of the difference divided by the oracle output norm. These measurements describe synthetic tensors, not language quality.

| Mode | Median relative output error | Worst case |
|---|---:|---:|
| Byte-rounded merges and reductions, separate scales (default) | 3.90% | 4.69% |
| Same, shared probability scale (diagnostic) | 8.82% | 52.93% |
| Byte-rounded merges, BF16 read reductions | 1.98% | 2.40% |
| BF16 merges and reductions, same packed inputs and plan | 1.97% | 2.45% |

The stored plan took **5,408 bytes** versus **10,368 bytes** for the same state and selected keys and values in BF16. This is a 47.84% reduction including byte exponents, excluding tensor objects, scratch memory and the rest of a model.

For nine cases at length 257, the default read with packed backward activations had median relative gradient error 4.68% and minimum cosine similarity 0.9985 on concatenated input gradients for a sum-of-squares objective. Keeping read reductions in BF16 reduced median gradient error to 3.15%. A separate test of 4,096 random 16-candidate score rows changed 53 best pairs (1.29%) compared with BF16 scoring. These scores were synthetic and the selection changes were not propagated into the output comparison.

## Running the checks

From this directory with PyTorch installed, run

```sh
OMP_NUM_THREADS=1 python -B -m unittest -v test_reference test_low_precision
OMP_NUM_THREADS=1 python -B check_low_precision.py
```

The first command also checks the FP64 oracle. The second prints the measurements as JSON. Use `prepare_packed` with `pack_decay` for natural-log decay inputs. Scalar gates and log scales have a singleton last dimension when packed. Reuse the returned plan across passes. Select `read(..., round_reductions=False)` for the lower-error control. The [packed example](check_low_precision.py) shows the complete call sequence.

Before using these modes for training, compare full generation, page retention and routing, clipped gradient frequency and wall time on the same development examples. Keep the two precision modes separate from changes in the attention architecture. This branch does not schedule those experiments.

## Grouped inference and routing

[Grouped implementation](grouped.py) · [Grouped tests](test_grouped.py)

Use `grouped.packed_bank(state, keys, values)` for a precomputed, disjoint background and exact prefix. With batch B, KV heads H, key width D and value width V, give it BF16 tensors shaped [B,H,2D,V+1], [B,H,N,D] and [B,H,N,V]. The last state column holds nonnegative mass. Keep the selected prefix and the active tokens out of the background. Supply only valid keys, with equal lengths across the batch. The function packs the state and exact tokens once.

At each pass, flatten the query group and position into Q per KV head. Call `grouped.read(plan, queries, active_keys, active_values, log_scales, strict=True)` with [B,H,Q,D] queries, [B,H,T,D] active keys, [B,H,T,V] active values and [B,H,Q,1] log scales. It returns packed [B,H,Q,V] outputs. The implementation tiles query products and unpacks the bank for each read. Account for this transient memory separately. The default matches the scalar byte simulation. Set `strict=False` to retain BF16 features, scores, probabilities, products and pairwise sums. Both modes round inputs and outputs to the byte grid.

For deterministic page selection, call `grouped.select(scores, ids, count=2)` with BF16 rows and unique nonnegative long IDs. Negative IDs mark unavailable candidates. Invalid scores are excluded before choosing the exponent. The helper returns selected IDs and a per-row fallback flag. If the rounded margin between the last selected and first excluded scores is at most twice the largest row error, it reranks the original row. Larger margins preserve membership because each score shifts by at most that error. It restores original order among selected scores with stable ties by candidate position. The original BF16 row must remain available during selection. This guard cannot recover information lost before BF16 scoring.

Run `OMP_NUM_THREADS=1 python -B -m unittest -v test_grouped` for bitwise checks against the scalar operator, permutation and tiling checks, invalid-input handling and ranking tests.
