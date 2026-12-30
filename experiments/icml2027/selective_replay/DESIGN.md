# Which activations should a streamed step keep?

**Prospective CPU work and storage study.** [Removing all inner checkpoints](../row_replay/README.md) saved matrix operations in a tiny model without a copy head. It could retain many vocabulary-sized tensors. Separate the first layers from the output projection and keep the real segment and group boundaries. Use only generated rows and metadata. No GPU, training receipt or change to a released path.

## Eight schedules

Keep the two serial local calls in their original order. Retain the original segment checkpoint and the outer group checkpoint whenever the row is strictly longer than the group. Keep `policy=None` and the native streamed checkpoint implementation. Do not vary based on free memory. Never cache a differentiable vocabulary slice between chunks.

| Schedule | BF16 vocabulary reuse | Layers kept within the segment | CE chunks kept within the segment |
|---|---|---:|---:|
| native | Off | 0 | 0 |
| cast | One per row | 0 | 0 |
| ce2 | One per row | 0 | First 2 |
| layer1 | One per row | First 1 | 0 |
| local | One per row | First 1 | First 2 |
| head | One per row | 0 | All |
| body | One per row | All | 0 |
| both | One per row | All | All |

The layer order starts with the H encoder in the hierarchical decoder and with the first causal layer in the flat decoder. The all-layer condition covers encoder and decoder layers. Keep state refinement as implemented. Chunk ordinals start at zero inside each invocation of a segment, including checkpoint reentry. An empty chunk consumes an ordinal. Keep any final partial tile. The `cast` comparator uses the [existing row scope](../stream_cast/README.md) throughout backward. Preserve a separate differentiable edge for each visit to the vocabulary. Keep CE chunk widths fixed within each experiment.

## Numerical check

Use the two tiny lexical configurations of [the previous grid](../row_replay/DESIGN.md), adding the 64-wide learned copy head as in the campaign. Use the same 16 slots in the same order, fixed reduction, unscaled initial AdamW rate and both outer group choices. Restrict this experiment to CPU BF16 autocast with cache disabled. The native model uses the original training path. Check effective slot inputs, top pages, all supervised scores and global sufficient statistics, gradients per rank and after reduction and clipping, parameters and AdamW moments after one update. Compare bytes. Confirm actual precision, trainable coverage and gradient coverage. Record discrepancies rather than relaxing an exact check. Meter dispatched matrix work and CE visits separately from numerical equivalence. Repeat the entire grid in fresh processes. Include uninstrumented reference and independent schedule checks. A match on one small update cannot validate a distributed optimization or learning trajectory.

## Metadata-only projection

Use the same two architectures at `1b` shape with a fresh synthetic 4,096-position plain segment, 256-target CE tiles and native positional and attention settings. Assume 2,048 active CE positions for the masked case and all 4,096 for AR. Use a group of 16. This covers a segment checkpoint but no outer checkpoint. It excludes accumulated prefix cost, additional rows and communication. Report actual forward and backward dispatched products and sampled unique live storage with [the prior accounting](../costing/probe.py). Include FP32 model, gradient bucket and two optimizer moments in persistent accounting. Run with fallback kernels disabled. Describe any metadata substitutions for data-dependent operators, including checks and ID routing. No dense-attention or language-model substitution. If a configuration fails, retain the reason. Never infer full-row or hardware memory safety from these figures.

Compare projected matrix work and sampled peaks only within the same shape and accounting. Label candidates dominated in both by a schedule with no worse sampled peak or counted work, with a strict advantage on at least one dimension. Compare work and storage against `cast` explicitly. Compare native with cast separately because the reduced conversion count is absent from the matrix count. Any later hardware qualification still needs a fresh reviewed permit, memory and synchronized time profiles, actual distributed replay and matched quality. No decision here can qualify transfer or unlock a benchmark.
