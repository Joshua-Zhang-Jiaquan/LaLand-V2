# Does the F2 outer replay bypass preserve an actively clipped continuation?

Use the [two-rank CPU rehearsal](../outer_ddp/DESIGN.md) with the original nested control and outer bypass, each in `cast` and `both`. Keep the production norm-1 clipping rule, unscaled losses, optimizer, learning-rate schedule, one vocabulary lease per row and two backward passes per rank. Change only the generated token distribution and number of steps. No private data or accelerator is involved.

## Fixture

Use three four-row updates of widths 256, 288 and 256 with 64-token segments and groups of two. Reuse the original generated rows from steps 1, 2 and 1 respectively, including their eleven sparse labels and corresponding linked row indices 3, 0 and 3. Keep every eighth generated token starting at offset zero. Replace the other seven positions with one shared token that changes at every step. This concentrates the output gradient while leaving rows distinct. Use the real update index for corruption and optimizer clocks. Require three active clipping events with distinct gradients and nonzero parameter updates. A norm at or below one fails the fixture.

## Comparisons

1. Build an independent unwrapped original `cast` reader per rank. Replay each rank's two local rows with explicit normalized losses. Gather the accumulated gradient vectors without DDP. Sum in rank order and divide by two. Verify all synchronized DDP gradient bytes against that reference, including the first local accumulation before synchronization.
2. Compute the FP32 norm from per-parameter Euclidean norms, then form the coefficient `1 / (norm + 1e-6)`. Multiply every reference gradient by that coefficient. Verify the trainer's norm and the bytes of all clipped gradients. Advance an independent unfused AdamW instance with the reference gradients. Match every parameter, group, step and moment.
3. For each of the four DDP paths, save model and optimizer to memory at step one. Finish steps two and three uninterrupted. Reload the snapshot into a fresh wrapper and optimizer. Require both replayed updates to match all uninterrupted numerics and execution traces exactly. Compare the original and bypass paths on all three steps, including the partially filled group and each no-sync accumulation. Use the existing rank-consensus and global-loss checks.
4. Report aggregate scalars and fingerprints only. Reject nonfinite or incomplete comparisons. Keep execution opt-in and single-threaded per CPU rank. Do not start at 11.7 GB or more of cgroup anonymous memory. Use the previous 14.6 GB runtime cap.

This checks the arithmetic of synthetic updates and in-memory model and optimizer restore. It cannot establish accelerator behavior, wall-clock gains, production restart reliability, or long-context quality.
