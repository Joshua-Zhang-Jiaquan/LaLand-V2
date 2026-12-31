# Combining replay controls on the cycle-four reader

This CPU experiment asks whether two reductions in checkpoint replay compose with the existing target offsets and shared decoder mask while preserving an optimizer trajectory. It accepts tiny generated cases only. No worker, training release, checkpoint writer or job definition changes.

The [outer study](../stream_outer/README.md) already varies bypass and retention with a row-local table cast. [Joint](../stream_joint/README.md) and [its distributed check](../joint_ddp/README.md) exercise offsets and mask sharing with native group replay. Here the two switches vary independently **on top of** all three input, mask and cast changes. [Active clipping](../outer_clip/README.md) supplies concentrated synthetic rows. The stock comparison is the aligned cycle-four implementation with native nested checkpoints and a matching 13-target tile.

Use `replay_budget.make(arm, bypass=True, retain=True)` with `replay_budget.inputs` and one `row_scope(net)` around one complete forward and backward. The [adapter](./__init__.py) binds a private copy of the outer dispatcher to the joint segment. Bypass calls the original group function directly. Retention removes inner layer and CE checkpoints. Every segment remains checkpointed in every cell, keeping chronological carry, lexical selection, residual read, two-level additions and FP32 gradient accumulation per projection. Each row gets one detached BF16 table and a new differentiable weight slice for each projection. The separate [padded derivative](../projection_grad/README.md) is outside this contrast.

## Measured CPU work

The [audit](audit.py) accumulates three ordinary rows and one linked row with 11 active labels per update. Each reader sees 256 then 288 positions, 64 per segment and two segments per group. The linked row moves from last to first. Empty target sets, a 32-position tail and a singleton final group exercise uneven replay. The objective uses the original global denominators with one CPU process.

Each candidate must match its uninterrupted stock reader byte for byte on initialization, registration order, input tensors, seeds, per-row losses and statistics, every trainable gradient before and after clipping, updated weights and AdamW state. The clip at 1 must engage and agree with a separate Euclidean norm and coefficient calculation. Each candidate also continues through the optimizer mutation on the same reader and repeats the second update from a strict in-memory checkpoint restore. Both the numbers and observed work must match. Lease, layout and trace scopes must be empty after each row.

[Observed totals](cpu.json) cover the two updates per reader. The norm ranged from 6.5724 to 7.0497 across the eight native updates. Each second update contributes to the counts once. F and H columns sum negative-infinity score fills. Gradient fills are counted separately in the report. CE counts include empty projections. The audit measures target `nonzero` in the model only, excluding the fixture's index oracle and host preprocessing.

| Cell | Bypass | Retain | Segment entries | CE calls | Table casts | Target nonzero | F / H score fills |
|---|---|---|---:|---:|---:|---:|---:|
| Native | off | off | 88 | 478 | 478 | 88 | 992 / 496 |
| Joint | off | off | 88 | 478 | 8 | 0 | 496 / 248 |
| Retain | off | on | 88 | 340 | 8 | 0 | 352 / 176 |
| Bypass | on | off | 72 | 414 | 8 | 0 | 432 / 216 |
| Combined | on | on | 72 | 276 | 8 | 0 | 288 / 144 |

There are 36 original segment entries and 36 ordinary replays. Nested execution adds 16 entries, one per complete group. The [integer model](../width_work/README.md) independently predicts the measured forward and backward counts, including two logical FLOPs per `mm` or `bmm` multiply-accumulate. These counts exclude fused local attention and biased forward `addmm`. Combined reduces this tiny matrix count by 21.90–22.55% across readers. The work counters measure neither duration nor memory use.

## Scaling risks

At 131,072 positions, two ordinary rows per rank, 4,096 positions per segment, group size 16 and CE tile 256, the same early-stop assumption gives 188 to 128 segment entries, 4,032 to 2,048 CE calls and 4,032 to two casts. This is arithmetic for a future control. Sparse targets and hardware replay may differ.

The [boundary calculation](../stream_outer/README.md) for a single 200M row grows from 38 to 346 MiB at 131K, 146 to 762 MiB at 262K and 426 to 1,658 MiB at 524K under bypass. It counts distinct BF16 K/V chunks and posting snapshots only. A row-local output table adds about 121 MiB. Keeping inner activations through segment replay can coexist with CE graphs, layer tensors and temporary gradients. One full FP32 logit plane over a dense 4,096-position segment would be 3.79 GiB. These quantities have different lifetimes and cannot establish a peak.

A future qualified comparison should first measure the joint nested cell and bypass without retention. Check every rank's peak allocated and reserved bytes, synchronized update duration, gradient reduction and optimizer restart before adding retention at a given width. No CUDA, DDP, throughput, fit or quality conclusion follows from this fixture.

## Reproduce

Use the Torch build recorded in `cpu.json` and run from `experiments/icml2027` on one CPU thread.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s replay_budget/tests -v
python -B -m replay_budget.audit | cmp - replay_budget/cpu.json
```
