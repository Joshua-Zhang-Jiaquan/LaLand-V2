# Which isolated backward pass varies on repeated inputs?

The generated D2 comparison reported different first-row gradient hashes before
synchronization, including on same-path restarts. This diagnostic tests two
possible sources independently. Use generated tensors only, before constructing
a model. Do not change the original comparison, tolerance or training code.

## Fixed observations

Use one process per device, seed 42 in a private CPU generator, FP32 standard
normal draws rounded to BF16, and a fixed independent BF16 upstream vector.
Run each forward and vector–Jacobian product three times with identical leaves
and no gradient accumulation. Compare repeats two and three separately to the
first and retain the maxima. Compare the first observation from each alternative
with the first default observation on **the same case**.

* Call [banded](../controls/attention.py) with one 4,096-token cut, two heads of
  width 64, a 256-token window and 128-token query tiles, as in the
  [local writer](../iterative/local.py). Use zero and 255 earlier keys and values.
  This produces 32 attention tiles with 128 queries and 383 key positions each.
  Differentiate with respect to Q, K and V together.
* Call [Pages.token_read](../architecture/archive.py) on a single BF16 chunk
  with 512 pages, two heads, 16 positions per page and width 64. This is the
  binary merge size at the end of the second cut. For 128 consecutive block
  boundaries use one most recent page and two distinct older pages. In one
  case all 384 reads are unique. In the other, four older pages each appear
  64 times. Keep the payload and upstream vector identical across cases.
  Differentiate with respect to the archive. K and V use this same operator.
  The repeated case tests collisions under stress without estimating their
  frequency in training. No future page or invalid padding is requested.

Run both operators with deterministic algorithms disabled and strictly enabled.
Repeat the attention cells with only the math SDPA backend enabled under both
settings. Restore caller flags on exit. A deterministic implementation can be
unavailable. Keep such cells visibly incomplete, and propagate other failures.
Record the attention backend only to the extent visible in the autograd graph.

## Interpretation

Hash contiguous FP32 expansions of the finite BF16 results with tensor boundaries
and shapes. Report only hash agreement, maximum absolute error, and the maximum
elementwise fraction of the original bound, absolute delta divided by
`1e-5 + 0.002 * abs(reference)`. A fraction above one exceeds the bound in
that observation. A hash mismatch alone includes differences such as signed zero.
A repeat mismatch establishes variation for that cell. A cross-mode change can
also reflect a different numerical implementation.

These probes omit learned weights, rotary projection, checkpoint replay, stream
overlap, DDP and AdamW. Three repeats can miss intermittent variation. They cannot
attribute the original failure, qualify a correction, time training or earn
optimizer credit. Recheck every proposed correction against the full registered
trajectory under the original numerical thresholds.
