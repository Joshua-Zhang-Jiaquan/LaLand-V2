# How much work can we remove from a streamed update?

**Prospective CPU comparison on generated rows.** At 65,536 positions and beyond, each rank processes two rows per update. The [training code](../training/train.py) currently performs separate forward and backward calls. It also checkpoints each segment and smaller operations inside it. The default 4,096 × 16 grouping adds another replay boundary beyond 65,536 positions. Compare the two scheduling choices without changing the training release, model, data order or objective. This exercise cannot authorize a job.

## Matrix

Use [the original model](../architecture/network.py), a generated vocabulary and two tiny configurations. Both use lexical retrieval with no router labels, two deterministic local state rounds and the same block and page sizes. The first uses a hierarchy and four-step masked generation. The second uses a flat autoregressive decoder. Treat them separately. The decoder contrast is outside this experiment.

For each configuration test FP32 and CPU BF16 autocast with cache disabled. Use 256 positions per row, four 64-position segments and CE chunks of 13 active slots. Compare one group of four segments against two groups of two segments. The latter activates the additional outer checkpoint. Both are deliberately small analogues. Long-document shapes and real hardware are outside this comparison.

| Treatment | Local calls per rank | Checkpoints within each segment |
|---|---:|---|
| Serial nested | 2 | Native |
| Serial reduced | 2 | Omitted |
| Paired nested | 1 | Native |
| Paired reduced | 1 | Omitted |

Keep the original segment checkpoints and outer group rule in all four cells. To disable inner replay only, pass `ck=False` into the segment computation. Always pass `policy=None`, including inside the segment. A nonempty policy could turn on the vocabulary cache or change segmentation. Keep the same per-call CE chunk cap. Pairing can change where the active slots fall inside each chunk. Do not apply any separate cast, route, projection, layout or approximation optimization.

## Identical inputs and global gradient

Use the fixed [generated rows](../transfer_qualify/fixture.py). Present their first 16 indices in order 0, 4, 1, 2, 3, 5, 6, 7, 8, 9, 12, 10, 11, 13, 14, 15. This puts two linked rows on one logical rank, one linked row on each of two ranks, and two plain rows on each remaining rank. Keep the 12 plain and four linked rows and every absolute seed identical across cells. Simulate ranks 0 through 7 sequentially on one CPU thread. Rank `r` processes slots `r` and `r+8` in that order. Combine its rows using the global [training objective](../training/objective.py), normalized answer weight 0.05, no auxiliary labels or state targets. Use seed 45, step 1, input corruption keyed by original global slot and model initialization seed 25076.

Use the trainer's world multiplier once per local loss. Average the eight gradient sets once in a fixed order, clip the global norm at 1.0, then use the training optimizer at its initial learning rate for one diagnostic update. Retain both local and global checks. A fresh native replay must reproduce the serial reference. The rank simulation exercises no communication or actual distributed synchronization.

## Readout

Compare each treatment to the corresponding serial nested call, without crossing decoder, precision or group. Check masks, targets, timesteps, input IDs and seeds by global slot. Count ordered route disagreements. Compare CE and auxiliary loss statistics per row, global component totals including the mean mass diagnostic, pre-clip gradients, clipped gradients, model weights and optimizer moments. Measure bitwise changes alongside relative L2 and maximum absolute discrepancies. Keep any numerical differences visible. Changes limited to low-order bits still fail strict replay. Only call a path numerically identical for observed fields that pass the byte checks. A single update cannot establish equivalent learning.

Count dispatched matrix products separately in forward and backward, including recomputation. Count `mm`, `bmm` and `addmm` at two operations per multiply-accumulate. Count entries to the CE head and active positions, including backward reentries. Treat counts as diagnostics of this fixture. They exclude other operators, communication, memory traffic and allocator behavior. A change in either count cannot establish an H100 speedup. Report all settings, including mismatches. Before any production consideration require independent device qualification of numerics, memory, complete step time, restart and downstream quality under the existing research gates.
