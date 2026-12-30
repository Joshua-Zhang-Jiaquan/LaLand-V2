# Which streamed update changes can preserve a complete step?

**Keep the rows serial for a strict replay.** On both tiny synthetic decoders, removing checkpoints inside a segment saved 14.29–16.18% of counted matrix work while preserving every recorded value. Pairing rows preserved all forward scores and ordered page selections but changed gradients and the optimizer update in every setting. Neither change has been qualified for H100 use.

[Design](DESIGN.md) · [Worker](worker.py) · [Study](study.py) · [Tensor comparisons](compare.py) · [Result](evidence.json) · [Review](review.py)

## Recomputing less

Both implementations retain the segment checkpoint. A group of two segments activates the outer checkpoint. A group of four spans the complete generated row so the extra checkpoint stays off. The counts sum work across a full update, including backward and recomputation. Both precisions had the same counts.

| Decoder | Outer checkpoint | Native matrix operations | Fewer inner checkpoints | Reduction | CE positions, native → reduced |
|---|---|---:|---:|---:|---:|
| Masked | Off | 2,431,180,800 | 2,047,311,872 | 15.79% | 5,826 → 3,884 |
| Masked | On | 2,686,959,616 | 2,303,090,688 | 14.29% | 6,764 → 4,822 |
| AR | Off | 2,683,043,840 | 2,248,802,304 | 16.18% | 9,312 → 6,208 |
| AR | On | 2,964,078,592 | 2,529,837,056 | 14.65% | 10,848 → 7,744 |

Counted operations use two per multiply-accumulate in dispatched `mm`, `bmm` and `addmm` calls. This excludes other kernels, optimizer work, allocator behavior, data movement and interconnect. The CE count includes repeat visits to the same active position. Each forward visits 1,942 masked or 3,104 AR positions. The reduced path saves exactly one visit per active position across forward and backward. For these rows it also removes inner body replay. The two savings have not yet been separated.

## Same loss can hide a different update

The paired mode uses one call for the two local rows on each logical rank. The native serial mode uses two. Both modes keep identical masks, targets, effective seeds and row placement. Pairing reduced the number of dispatched matrix products, for example from 17,624 to 9,522 with the nested masked path and no outer replay. Their total matrix work stayed exactly the same.

| Decoder | Precision | Relative L2 change in global gradient | Largest absolute change in updated weights | Weight elements changed |
|---|---|---:|---:|---:|
| Masked | FP32 | 1.9203e−7 | 5.2527e−7 | 2,235 |
| Masked | BF16 | 0.002094 | 0.0005921 | 27,673 |
| AR | FP32 | 1.6932e−7 | 5.5414e−8 | 2,756 |
| AR | BF16 | 0.001594 | 0.0005782 | 37,383 |

All four entries describe paired nested versus serial nested. The paired reduced path yielded the same recorded discrepancy metrics. Both group settings agreed. Every paired treatment changed local and averaged gradients, clipped gradients, AdamW moments and resulting weights. All 128 ordered route pairs, per-row scores and five global component totals including the mass diagnostic agreed. The norm stayed below 1 in every reference cell, so this comparison does not exercise clipping under saturation. The study isolates an update discrepancy. It cannot distinguish a particular kernel, accumulation order or rounding operation as its cause.

## Scope and checks

The [fixture](../transfer_qualify/fixture.py) supplies 16 rows of 256 positions. The tiny lexical models have no learned copy head. The 200M [campaign recipes](../campaign/matrix.py) do have one. Each diagnostic uses the default unfused AdamW learning rate of 0.0003 and the specified slot seeds. Production uses its own schedule and seed roots. Eight logical ranks run serially in a fixed reduction order on one CPU thread. There is no DDP or actual distributed reduction. The masked model uses a four-level corruption schedule with one sampled training pass. The flat AR model uses a causal decoder. No decoder performance comparison is intended.

The worker checks coverage of every trainable gradient on each rank, verifies complete AdamW moments and their step, and observes the actual write projection precision. Separate tests compare an uninstrumented native module, exercise a changed neighbor, validate the world multiplier, check explicit matrix products and reject mutated receipts. A development run stopped after four settings when the shared host approached its memory budget. We then strengthened gradient, optimizer and projection coverage checks. All four initial measurement records reproduced under the stricter checks. Only the two full runs with the reviewed worker enter this result. Each includes an additional independently initialized native replay per setting.

The next useful comparison separates inner layer replay from CE recomputation. Avoid assuming the full reduction can fit on hardware. Saving more activations may keep several FP32 vocabulary planes and BF16 casts alive simultaneously. The existing [65K execution policy](../long_training/policy.py) and the [row cast reuse study](../stream_cast/README.md) use different execution choices. No trainer, release or hardware gate has changed.

## Reproduce

From the repository root use the recorded Python, NumPy and PyTorch versions with the architecture dependencies installed. CPU instruction choices can affect bitwise replay across machines. Use a fresh scratch directory.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
set -eu
root=$(mktemp -d)
pin=dbc93ce5815fbda5745f2d6b177000905dd4e06d94e3ee3153a94678794b328d
test "$(python -m row_replay.worker --identity)" = "$pin"
for copy in a b
do
  mkdir "$root/$copy"
  for i in 0 1 2 3 4 5 6 7
  do
    python -m row_replay.worker --setting "$i" --expected "$pin" > "$root/$copy/$i.json"
  done
done
python -S -m row_replay.review --pair "$root/a" "$root/b" > "$root/ledger.json"
cmp "$root/ledger.json" experiments/icml2027/row_replay/evidence.json
python -S -m row_replay.review
python -m unittest discover -s experiments/icml2027/row_replay/tests
```

All 20 CPU tests passed. Two complete executions produced SHA-256 `3ceafab6a6922b6795a46be7b123900d7c82dd5589f10c9160d5a0e037e5f4ad`.
