# Memory during streamed control training

The original dense implementation in `b1d811e` concatenated each segment with
the full preceding K/V tensor. Passing nested cache records directly to
non-reentrant checkpointing kept these growing prefixes alive. For `S`
equal segments, the retained prefix payload before backward was at least
`(S - 1) / 2` complete K/V caches.

Dense training now appends one immutable pair of tensors per segment.
Rotated keys own their allocation. Copying the values isolates them from
the packed QKV projection. SDPA still sees exactly the same contiguous
prefix for cached attention. That temporary is reconstructed during replay.
Inference keeps the existing tensor cache. All five control families flatten
checkpoint inputs so the enclosing checkpoint can manage tensor lifetimes,
including cache and rotary tensors nested inside tuples.

## Synthetic CPU checks

Run from the repository root with one CPU thread.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1
python -m pytest -q experiments/icml2027/controls/tests
python -m numerics.cache
```

The cache probe used BF16, one layer, one row and 16 segments of 64 tokens
on PyTorch 2.8. It counted unique live K/V storage immediately before
backward, divided by the size of a complete dense cache. The original
measurement is recorded in `../numerics/cache-b1d811e.json`.

| Family | Replay group | Original | Patched |
|---|---:|---:|---:|
| Dense | 1 | 7.59375 | 0.93750 |
| Dense | 4 | 7.59375 | 0.75000 |
| Dense | 16 | 7.59375 | 0.93750 |
| Window | 4 | 0.92285 | 0.18457 |
| Sparse | 4 | 2.00000 | 1.00000 |
| Hybrid | 4 | 2.00000 | 1.00000 |

Separate tests observe weak references to backing storage, including
temporaries during backward replay. They compare all returned tensors
and every parameter gradient against an uncheckpointed reference with
exact CPU equality in FP32 and BF16. The dense reference explicitly
reproduces the original concatenating cache.

The linear bound concerns unique persistent dense K/V tensor payload.
At 524,288 positions and BF16, one complete cache per row requires 7 GiB
for 200M and 18 GiB for 1B. Model state, gradients, activations, allocator
overhead and SDPA workspace are additional. Dense arithmetic remains
quadratic. The number of references to chunks and the work of assembling
prefixes can also grow quadratically with segment count. Sparse archives
retain binary merges at replay boundaries. Validate peak memory, throughput
and numerical agreement on each GPU shape before promoting it.
