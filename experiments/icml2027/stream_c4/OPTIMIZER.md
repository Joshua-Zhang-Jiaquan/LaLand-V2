# A controlled optimizer replay for the 65K slowdown

**31 December 2026.** Compare the four [streamed variants](README.md) inside a single unmodified optimization schedule. This protocol permits a generated CPU rehearsal. Any H100 measurement belongs to the scheduler owner, in a disposable worker after resource review. It cannot run as part of a live training process, count toward credited optimizer hours or use confirmation inputs.

## Reasons to measure

Under 65K training each rank sees two rows, one at a time. The idle intervals, repeated casts, replayed layers, work imbalance and numerous small dispatches are all plausible bottlenecks. The [operation audit](../stream_limits/README.md) gives a sensitivity calculation. To distinguish the mechanisms we need the real loss denominator, a distributed backward and an optimizer update, including communication.

## Fixed schedule

Pin the cycle-four seed-42 F2 step 8,954 [profile and checkpoint](../window_gain/evidence/windows-8954.json). Begin again from those exact model weights, optimizer tensors, group settings, counters, release and training cursor for each mode. Use the unmodified step schedule for 8,955 through 9,074 inclusive. The first release has eight remaining updates. At 8,963 the next release begins. Verify both. Each update has sixteen 65,536-position rows and 1,048,576 physical positions. Enforce the original two rows per rank in order, with only the final backward synchronized. Use the registered learning rate at each cursor, original global objective weights, 4,096-position segments in groups of 16, 256-target CE chunks, one global gradient clip and AdamW.

Keep four modes. Native uses the original implementation. Cast reuses one detached BF16 vocabulary per streamed row. Retain skips only inner replay. Both uses the two interventions together. Every treatment runs the same alignment and residual reader and receives the same target seeds. Leases must close before the next row, clipping, optimization or any exception. Keep the original recipe including its packed policy. Verify that the actual 65K path is streamed.

## Order of evidence

1. Generated CPU rehearsal. Check the native update against the adapter in every mode, including untimed full gradients, model, moments, counters, clipping, learning rates, training losses and restarting at the intermediate step. Use the local CPU BF16 dispatcher only for this rehearsal. It cannot establish a CUDA result.
2. Hardware qualification. In fresh processes on one eight-H100 node compare restored fingerprints and the first two consecutive updates, then repeat from the original checkpoint. Compare unrounded objectives and components, pre-clip and post-clip gradients and all model and optimizer tensors. Any mismatch stops timing pending investigation. Check the registered sequence of global row denominators and data hashes. Measure reserved, allocated and board memory. A failed attempt is part of the cost record.
3. Timing. Each mode starts in fresh processes from the same pin and rank order. Use native, cast, retain, both, then the reverse order on the same ordered board UUIDs. Use 20 warmup and 100 timed updates per treatment. Compare **total positions divided by summed synchronized maximum-rank seconds** over identical steps. Account separately for warmup, allocation, loading, barriers outside the timed section, failed attempts and teardown. Do not fingerprint inside a timed update. Record peak memory and independent periodic busy and power samples over the same update intervals.
4. Report gains over native and the interaction in seconds for the combination. Use paired resamples of ten consecutive ten-update blocks with the same block indices in each replicate, 10,000 draws at seed 42. Require positive paired lower bounds on saved seconds and positive means in both orders before proposing a speed gain. Verify the original memory safety gates, restart, development quality and execution evidence separately. A correct CPU replay or a high end-of-update busy sample is insufficient for promotion.

The genuine hardware comparison is optional and requires accounting against concurrent commitments. This supplement supplies no submission path. Never call the full training runner or write its latest pointer, checkpoint payload, event history, allocation receipts or promotion markers in a probe.
