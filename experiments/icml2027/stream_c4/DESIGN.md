# Can a streamed training row use more activation memory to reduce replay?

The four active cycle-four readers switch from packed 16K batches to two serial 65,536-token rows per GPU. The F2 execution trace recorded approximately 1.83 billion matrix FLOPs per position at 65K versus 1.35 billion at 16K. Much of the extra work was recorded during gradient-enabled backward, where activation checkpoint recomputation runs. The native 65K path has considerable memory headroom. This study is local only. It makes no change to live training, scheduling, releases or weights.

## Variants

Preserve the aligned copy head, lexical writer, per-layer state, positions, masks, token order, parameter names and FP32 optimizer. Test all four F1/F2/H1/H2 readers, including the residual reader wrapper on second reads. No SDPA kernel, precision policy, parallelism, data grouping, denominator or attention change.

1. Native hierarchical checkpointing with its original vocabulary casting.
2. The same checkpoints with [one vocabulary cast per row](../stream_cast/README.md). A detached BF16 copy shares neither its autograd edge nor optimizer state between projections.
3. Preserve the whole-segment checkpoint but retain its inner layer and cross-entropy activations during recomputation. Remove the nested layer and per-tile CE checkpoints inside that segment. Keep the outer group checkpoint rule intact. No packed policy.
4. Combine the two changes.

Cross the four variants with an outer group that fits exactly and one that requires replay. Freeze the same segment boundaries for each paired test. A boundary change would also change reduction order and could change the writer. On the GPU schedule a 4,096-position segment can expose up to 4,096 × 248,070 vocabulary values. One FP32 plane alone is 3.79 GiB. The whole-row BF16 conversion is about 121 MiB. Test separate costs before combining them. No estimate is a peak-memory measurement.

## Correctness gate

Use tiny versions of the actual aligned readers and generated AR targets. Validate byte-level identity of initial tensors, forward outputs, every trainable gradient, parameters and AdamW states on CPU BF16 with the autocast cache disabled. Confirm the cast lease spans exactly a single row through backward and is empty before optimizer updates. Audit a second update after serializing and restoring the full model and optimizer. Record any nonidentical result. Distinguish a change of gradient accumulation order from a changed causal computation. Fail closed on non-finite data. Require agreement on exact prefix isolation in the native and trial architectures.

Count actual BF16 tied-table conversions at their FP32 source, compute forward and replay projection counts, and use operation counts as work proxies only. Synthetic measurements are ineligible for production qualification. Any successful change still requires independent DDP replay and a separate reviewed device comparison before changing the registered schedule.
