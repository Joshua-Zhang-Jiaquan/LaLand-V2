# What is still expensive after decoder replay?

[Reproducible counts and hurdles](TABLES.md) · [Registered study](../graph_device/DESIGN.md) · [Prior clock](../stable_device/TABLES.md)

[Using the measured replay clock](MEASURED.md) · [Current allocation cost](../graph_account/TABLES.md)

To reach the 169,454 positions/s reference on this calculation requires another 2.861 seconds per update. No measured 262K replay clock enters that calculation.

A replayed D2 update still has **3.624087 PFLOPs** under the training
matrix convention. The 28-layer decoder takes 64.75% of that count,
vocabulary projections 22.11% and the frozen teacher 11.72%.
Those are arithmetic shares. The decisive performance measure is synchronized
time for complete updates, including both rows, teacher, gradient reduction,
clipping and AdamW.

## What to test next

1. **Measure the frozen teacher on every rank.** First isolate
   [row-local BF16 weight reuse](../teacher_cast/README.md) against the exact
   original extraction. If the teacher still matters, compare capture of the
   31 continuation cuts per row against that same eager path. Leave the first
   cut eager because it has no prior carry. Refresh input IDs, native rotary
   tensors, absolute position counts and **all 20 layer carries** before every
   replay. A captured Python offset would silently freeze the background
   adjustment. Preserve the 129-entry continuation scan, keep independent
   output storage until the target row is complete and restart from empty
   history on row two. This path has no teacher gradient. A stale target
   would still change every student update. Check exact targets and RNG for
   both row types, two fresh updates and both restarts.
2. **Test decoder cast reuse inside the graph if the first change falls short.**
   The [row projection prototype](../row_projection/README.md) provides a
   numerical control. A captured version needs stable BF16 input addresses
   refreshed from current masters before each row, including after AdamW and
   restore. Both graphs must use the refreshed payloads. Return a fresh FP32
   master gradient on every use. Preserve all 197 parameter edges, tied
   contributions elsewhere, input derivatives and no-sync order. Sharing one
   differentiable cast could silently accumulate in BF16. Retain independent
   result copies unless a separate ownership proof covers graph overwrite.
   Check two different rows and upstream gradients, exact inventories before
   and after clipping, optimizer moments, aliases, restart and peak memory.

These are prospective tests. Both address every rank. Changes to empty
segments alone miss the four two-plain ranks. On mixed ranks the training
state objective remains active even without CE targets. The current
vocabulary workspace alternative saved only about 0.59 ms per isolated
ordinary segment. Larger tiles, joint gradient aggregation or skipping
decoder derivatives would change the numerical risk substantially.

## How to decide

Use the **new integrated** timing envelope when available. Divide a positive
remaining gap by 62 for teacher continuation cuts, or 64 for decoder segments,
to obtain the required average saving per call if one intervention alone must
close it. For measured critical duration C and remaining gap G, an isolated
phase would need a factor C/(C−G) if C > G and the rest were fixed. When
C ≤ G, no finite acceleration of that phase alone suffices under that model.
For a teacher-only screen compare G divided by the measured step duration
with the reported warmup half and deletion sensitivities. They recompute the
slowest rank at each warmup update but cannot predict later overlap.

The [isolated tests](../unit_summary/TABLES.md) use different sets of four
cards. Decoder timing includes staged input copies and fresh gradients.
Vocabulary timing uses one ordinary segment, a synthetic copy alternative
and a separate table cast. Neither captures real teacher work, checkpoint
interleaving with the other components, DDP waits, mixed labels or full
allocator lifetimes. Adding the two deltas or multiplying isolated speedups
cannot give an integrated rate. Even a favorable component contrast requires
exact numerical requalification on eight cards and a new matched 20+100
timing window with all memory checks. Keep the two reference markers
conditional. The larger one also requires measurement at 262K.

## Derivation

* [Segment replay](../replay_row/__init__.py) saves only the final hidden
  and detached mass. [The VJP](../decoder_graph/body.py) repeats the full
  decoder. Matrix cost is one initial forward, one repeated forward and
  two derivative products per ordinary matrix. [The teacher](../architecture/network.py)
  runs once per cut without a derivative. The target basis is applied on
  both student visits. Count two FLOPs per multiply-accumulate, the padded
  local attention rectangle and its backward reconstruction, and the
  single-sided clock and alignment derivatives. [The inventory](__init__.py)
  reconstructs these from shapes and checks each phase and rank total against
  [predictive_work](../predictive_work/README.md). Nonlinear, index, collective
  and optimizer work is outside this convention.
* [The graph engine](../decoder_replay/__init__.py) stages nine tensors on
  the first call and ten on backward. Four carry gradients. The output
  sizes reconcile with the [unit contract](../decoder_unit/validate.py).
  Count tensor payload once per destination, excluding strided holes.
  Copy calls count tensor operations, independent of kernel dispatch.
* [The CE head](../state_device/vocabulary.py) receives 16 tiles per ordinary
  segment. Linked rows use 31 empty calls and one partial tile per visit.
  Each pass has 6,148 nonempty and 124 empty calls across all ranks. Only
  the 6,148 nonempty calls produce a table derivative in backward. The
  logit column counts FP32 expansions alone.
  Additional BF16 storage, log-softmax outputs, VJPs and traffic are excluded.

## Reproduction

From `experiments/icml2027`, run single-threaded standard-library Python.

```sh
ulimit -v 130000
python -BS -m unittest discover -s replay_work/tests -v
python -BS -m replay_work | cmp - replay_work/TABLES.md
python -BS -m replay_work --timing graph_device/timing.json --sha256 "$TIMING_SHA"
```

The last command is optional. Supply a separately authenticated replay
timing envelope and its exact SHA-256 file digest after numerical and
trajectory checks. The reader validates the public rate, intervals, prefix,
memory and warmup summaries. It cannot authenticate the release, individual
states or allocation from a summary alone. With no envelope it uses only the
pinned earlier clocks and does not claim an integrated replay measurement.
