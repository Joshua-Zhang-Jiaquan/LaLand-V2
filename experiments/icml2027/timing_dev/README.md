# Where each screen spends time

This offline reader decomposes the single-attempt, 512-step development runs in the decoder comparison. It verifies the schedule and final result, matches the scheduler charge to the closed attempt and checks every event in the trainer ledger. Source data stay private.

* The first two updates include startup, the first two snapshots, both restores and the trace/replay. They form one disjoint interval.
* From update 3 on, training is the sum of the individual synchronized step durations. Time from the preceding ledger event through the current update, minus that duration, is charged to validation and synchronization on validation steps. On all other steps the difference is shown as an ordinary residual. These residuals can include logging, synchronization and time-counter overhead. They are not kernel-only timings.
* Checkpoint time after update 2 spans the recorded update event through the end of publication and pruning. Exit is the remaining interval. The reader checks that the components sum to the final trainer cost. Eight H100-hours correspond to 3,600 wall seconds.
* A first price alarm can follow an expensive scheduled validation that crosses the threshold. The trainer checks the alarm just before each development pass. A saved checkpoint's measured price includes its development pass. Thus publication can overshoot the threshold. Keep the actual costs and the separate matched-price procedure.

The native rate uses only the qualifying profile. The effective trainer rate divides 268,435,456 positions by the recorded elapsed time through exit. Provisioning and scheduler shutdown appear only on the separate bill. None of the eight cells uses a teacher.

```sh
python -m timing_dev --private "$PRIVATE" --group hl --out "$NEW_OUTPUT"
```

`stack` uses S17 and S27. `hl` uses S17, S21, S25 and S26. `masked` uses S17, S21, S27 and S28. `all` covers both stacks and both decoders. Collect all receipts for a group before any finalist continuation.
