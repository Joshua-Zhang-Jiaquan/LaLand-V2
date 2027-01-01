# Can the 256-target D2 head reuse FP32 scratch exactly?

This is an isolated generated CPU or single-device diagnostic. It has no
admission, optimizer credit or training authority. Preserve the original
worker, strict numerical policy, tile size, table edges and reduction order.
No result gives an end-to-end rate.

## Fixed work

Use one ordinary segment with 4,096 independent generated hidden vectors in
16 ordered tiles of 256. H100 uses the 200M dimensions, a 640-wide hidden
vector plus 32 alignment coordinates, a width-256 projection and 248,070
active rows of a padded 248,320-row FP32 table. The one-thread CPU mirror
keeps the row counts but uses the tiny dimensions. Use generated fixed
weights and a different paired input at each observation. Keep the original
uncached BF16 autocast, one detached table conversion per segment trial,
per-tile BF16 weight derivative and fresh FP32 padding. Checkpoint the whole
segment once and observe forward, replay and backward. A generated copy
alternative in the log domain supplies varying CE gradients scaled by the
ordinary D2 global coefficient. No decoder, actual pointer search, teacher
or rank communication is timed.

Compare the unmodified [device CE](../state_device/vocabulary.py) with an
isolated replacement of the loss after the very same two linear products.
The candidate stages BF16 logits in FP32 scratch and retains fresh native
FP32 log probabilities. For the first derivative, write one signed target
per row into zeroed FP32 scratch, use the original ATen log-softmax VJP
into the staging buffer, clear the target slots and return fresh BF16
gradients. Disallow ignored targets, changed tile shapes, approximate
exponentials, concurrent streams and higher derivatives. Empty tiles keep
the original path. The FP32 workspaces are private to a call with no shared
storage with any input, saved tensor or returned value.

## Controls and timing

Require exact finite losses and gradients including signed zero. Check
0, 64 and 256 targets with repeated IDs, signed upstream values and zeros,
both table and hidden paths, stale workspace contents and a fresh in-memory
head and AdamW restart. Include a direct comparison of the BF16 logit
gradients and a full 16-tile segment repeat. Any disagreement or policy,
input identity, ownership or replay failure invalidates timing. Test code
may exercise failures on generated inputs only.

Warm up four matched pairs. Time 16 fresh pairs alternating native first
and candidate first. Charge the workspace setup, lease, BF16 projection,
loss and complete VJP in the measured segment. Use the default stream,
synchronized elapsed time and stream events on CUDA. Use a monotonic host
clock for the CPU mirror. Separate forward and backward at a single event
boundary without an internal synchronization. Check every pair outside the
interval. Report aggregate durations, ratios of sums by order and overall,
wins, logical workspace sizes and allocator peaks. Keep individual timings
and all tensors private. A difference includes changes in dispatch,
allocation and backward writes. It cannot identify hardware bandwidth,
predict eight-rank throughput or certify a production change.
