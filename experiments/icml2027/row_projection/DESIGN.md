# Can we avoid repeating the decoder weight casts within a row?

The [262K profiles](../width_activity/TABLES.md) show spare memory and modest periodic device activity. These measures cannot isolate a bottleneck. The [predictive-state candidate](../state_device/README.md) already converts the large tied vocabulary prefix once per row. Its other projections run in uncached BF16 autocast. Test whether reusing the values of four decoder projections per layer can preserve the training result.

## Treatment

Use the same predictive student, teacher tensor, row seeds, serial backward, loss scaling, 256-position CE tiles and checkpoint boundaries in both paths. In the new path convert the FP32 masters of each bias-free causal QKV, output, gate/up and down projection to a detached BF16 value once per row. Share only the values across all segments and their checkpoint replays. Give each use its own backward cast to FP32 before accumulation. A shared differentiable cast could sum in BF16 and change the update. Clear every temporary binding before closing the row. Keep the original weight objects, optimizer, native module names and checkpoint schema.

Test separately from any lexical planning change. Count actual conversions from original master storage. Derive the incremental resident BF16 payload, the eliminated conversion volume and unchanged matrix work. Do not report logical conversions as hardware bytes saved.

## Qualification

First use generated CPU inputs only and one thread per process. Require byte-identical local scores, row losses, teacher signals, all gradients, preclip norm, clipped gradients, post-update model and AdamW moments across ordinary, linked and empty tiles in each tiny P1, P2, D1 and D2. Recreate the two modes and resume from a serialized checkpoint across the synthetic width boundary. Reject or catch stale, moved and aliased parameters, escaped callbacks, nested rows, unsafe precision, changed versions and partial backward. Mutations via raw storage or untracked tensor access remain outside this check.

Then compare the unchanged [generated D2 rehearsal](../generated_step/ROWS.md) on two loopback Gloo ranks with and without row projection reuse. Repeat both updates and the restart. No worker imports this experiment. A future hardware decision would require numerical replay, device profiling and a clear timing gain at comparable memory. Extra dispatch, autograd callbacks and persistent BF16 storage can make the candidate slower. This local test authorizes no training change.
