# Can the predictive reader clear the short stages?

The [131K numerical diagnostic](../generated_device/README.md) compares replay and gradients on the first multi-group stage. That stage does not cover the first **6,778,774,528 positions per student**. The shorter stages have different execution policies and share the remaining screen budget.

## Development diagnostic

Use only generated IDs with fresh seed-42 student and teacher weights. No training rows, checkpoints, held-out cases or stored teacher files enter. Retain the teacher in all measured updates. Ignore data loading time only to the extent that generated rows differ from the real input source. Price any device use under diagnosis, with zero training credit. No change to the active release or admission tests.

| Stage | Global rows × width | Per rank | Study |
|---|---:|---|---|
| 16K | 32 × 16,384 | One packed group of three ordinary and one linked row | Native execution and restart |
| 65K | 16 × 65,536 | Two serial rows with gradient synchronization on the second | Native versus [retention and cast reuse](../stream_state/README.md), each with restart |

At 65K the student processes exactly 16 segments of 4,096 positions. The original code already avoids the group replay at this size. The candidate retains intermediate layer and vocabulary activations under the existing segment checkpoint and shares one detached vocabulary cast within a row. It never changes the per-tile gradient path. No change to routing or reduction order is proposed. At 16K use the original packed policy without those changes.

## CPU proof before hardware

Use a tiny D2 and frozen random teacher in two CPU Gloo processes with one thread each. Scale the first stage to eight rows and the next to four, both of width 128. Keep global normalization and three-to-one ordinary versus linked proportions. The student forward uses BF16 autocast without caching. On CPU the teacher uses the original FP32 target routine. Match the two consecutive update numbers of each stage, learning rates, row assignments, ranks, masks, labels, inputs, teacher output, every loss component, unclipped and clipped gradients, and final model and AdamW fingerprints. Compare the uninterrupted second update to restoring the first in fresh objects. Require exact agreements. Also check that row scopes close before optimizer mutation, synchronization occurs at the intended time, and no training payload survives.

Do not infer numerical agreement on device, throughput, memory safety, time to a target loss or training feasibility from CPU counts. A later hardware proposal would require separate review, release, budget, numerical and 120-update profiling checks. The two earlier lengths cannot inherit a measured rate from the 131K experiment.

## Supplemental synchronized gradients

After the original comparison, a review identified a missing placement. In the tiny first two streamed updates the sole linked row falls in the first, unsynchronized backward. Start a second comparison from fresh weights at indices 8,837 and 8,838. Now the single linked row occupies the synchronized slot on alternating ranks. Check identical observations including restart, require the AdamW step counter for every trainable parameter to match the local number of updates, and require all original packed and streamed records to remain unchanged. Do not combine the two fresh trajectories into one learning curve.
