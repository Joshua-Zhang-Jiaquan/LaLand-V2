# Does skipping outer replay preserve an accumulated F2 optimizer update?

Use generated CPU inputs only. Keep the aligned cycle-four F2 residual second read, ordinary stream segment checkpoint, per-row vocabulary lease and group sums. Compare these three implementations within each of `cast` and `both`.

- The original [cycle-four model](../stream_c4/__init__.py) supplies the nested reference.
- The private [outer checkpoint model](../stream_outer/model.py) runs with bypass disabled. Require the same arithmetic results and segment body entries as the reference.
- The same private model runs with bypass enabled. Require the same arithmetic results, one forward and one ordinary backward segment visit per cut, and zero replayed group bodies.

## Frozen fixture

Two single-thread CPU ranks use Gloo, the fixed 64 MiB DDP policy, BF16 autocast without caching, FP32 weights and unfused AdamW. Use seed 42 and two global four-row updates. Keep the trainer's rank stride, corruption seed rule, learning-rate schedule, cross-rank loss denominators, norm-1 clipping and synchronization on the second backward only. Each update has three plain rows and one sparse linked row. The linked row moves from the second backward on rank one to the first backward on rank zero. Eleven sparse labels include targets on opposite sides of a group boundary and leave some segments empty.

Use 64-position segments, two per group and 13-target CE tiles in all three implementations. The first update has 256 positions per row and two full groups. The second has 288 positions, with a third group containing one partial segment. The tiny reader supports these shapes. At 131,072 training positions, two groups contain sixteen segments each. The fixture checks multi-group behavior at smaller dimensions.

## Acceptance criteria

For every path compare uninterrupted update two with a fresh DDP wrapper and optimizer restored from the serialized step-one state. Use strict parameter loading and verify the restored model, Adam moments, counters and parameter groups before continuing. Compare local outputs, normalized losses and first-row gradients across treatments. Require the two ranks' unsynchronized gradients to differ and their synchronized gradients to agree. Check global component totals against the individual rows. Require byte parity of synchronized gradients before and after clipping, resulting parameters and optimizer state. Keep distinct counts for checkpoint requests and actual body entries because non-reentrant replay can stop early. Record clipping activity, including any inactive update.

Record aggregate counts and deterministic fingerprints only. Repeat in a fresh process to check reproducibility. Any discrepancy blocks a numerical parity finding. No timings, acceleration, memory fit, NCCL behavior, production restart, long-context quality or deployment eligibility can be established by this test.
