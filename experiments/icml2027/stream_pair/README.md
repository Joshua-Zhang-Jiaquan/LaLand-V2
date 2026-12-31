# Two streamed rows per logical rank

This generated CPU check asks whether the student can process the two local rows in one forward and backward while reproducing the serial optimizer update exactly. It extends [row replay](../row_replay/README.md) to the actual tiny P2, D2 and F2 constructors with alignment and copying, a frozen training-only teacher for P2 and D2, and active norm clipping. The output is [an aggregate report](cpu.json). No trainer or released model imports this study.

## Fixed comparison

- Use eight logical ranks on one CPU thread. Rank r receives slots r and r + 8 in order. The 16 generated slots include 12 plain and four linked rows. Ranks 0 and 1 receive plain then linked, ranks 2 through 5 receive two plain rows, and ranks 6 and 7 receive linked then plain.
- Each row has 768 positions, three 256-position segments, groups of two and a 256-target CE tile. All arms keep native group, segment, layer and CE checkpointing. Every call uses uncached BF16 autocast and `policy=None`. No short-context packing, retained layer variant or vocabulary lease is involved.
- Two synthetic spans per linked row contribute seven CE targets in the final segment. The first two linked segments have no active targets. Seven out of eight ordinary positions share a constant token to exercise clipping. The tiny teacher generates each row's detached target once before comparison. It uses generated parameters and clean IDs. Its outputs stay fixed when the student batch shape changes.
- The [training objective](../training/objective.py) gives ordinary CE weight 0.95 over 9,216 positions, answer CE weight 0.05 over 28 targets, and state weight 0.01 over 16 rows for P2 and D2. Each local call includes the world multiplier. Average rank gradients once in fixed order before clipping at 1.0. Record both moments and weights after one unfused AdamW update.
- Seed 42 initializes each student. Slot seeds and the learning rate use the registered cursor at step 10,883 with its inclusive token count. AdamW starts empty. The test makes no claim of restoring training history. The logical ranks execute sequentially without a distributed reducer.
- The serial control repeats the complete update without instrumentation. It must reproduce the observed serial losses, statistics, local gradients, averaged and clipped gradients, weights and optimizer state byte for byte. The observer verifies input slices at checkpoint replay and all selected targets and tile lengths on forward.
- A partner intervention changes only the other row's tokens, seed and teacher features when present. It holds the loss on the selected row alone. Both directions of one pair of each kind must preserve selected CE, auxiliary statistics, page order and gradient values. The changed partner must produce a different CE.

## Separating the two effects

The primary treatment runs both rows together and backpropagates their combined loss. The split control runs the same two-row forward twice and takes one row's loss on each pass in original order. This extra computation diagnoses numerical differences and is excluded from the primary comparison.

A second control tests the last segment on the two linked-first ranks. Its 263 selected targets are seven linked then 256 ordinary. The default paired split projects 256 followed by seven. A private receiver passes explicit split sizes of seven followed by 256 to the unchanged segment code. All target IDs, order, inputs, scalar objectives, layer shapes and the upper bound on CE tile size stay fixed. The receiver delegates every model call to the original tiny instance. This control measures local gradients only.

Signed row summaries are treatment minus serial. CE is divided by active targets per row. Auxiliary values have their original per-row units. Global statistics include the batch-mean background diagnostic. The comparison counts differing element bits and uses the serial gradient norm as the denominator for relative L2 error. The extra paired-versus-split diagnostic takes split as the reference.

## Result on this fixture

**Keep the serial path for exact replay.** Every row's CE and auxiliary outputs, ordered route pairs and all five global statistics matched. The uninstrumented control and six partner controls per arm passed. Backpropagating both rows together in all three arms changed gradients before and after clipping, both Adam moments and parameters.

| Arm | Relative L2 before clipping | Relative L2 after clipping | Changed weights | Largest absolute weight change | Split relative L2 before clipping |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2 | 4.3595e-4 | 3.8116e-4 | 29,997 / 57,699 | 2.5349e-5 | 4.5799e-6 |
| D2 | 4.2812e-4 | 4.1388e-4 | 33,136 / 57,699 | 4.9403e-5 | 3.9187e-6 |
| F2 | 3.2407e-4 | 3.2370e-4 | 30,475 / 57,691 | 1.8047e-4 | 4.7104e-6 |

Splitting the backward recovered the serial local gradients exactly on both kinds of plain-first ranks. The residual on linked-first ranks was confined to vocabulary gradients. Restoring the original CE boundaries removed every remaining difference on these ranks with split backward. With the combined backward, the restored boundaries still left over 87,000 differing local gradient elements across the two ranks in each arm. These controls isolate sensitivity to combining gradients and to CE splitting on this fixture. They do not identify a particular kernel as the cause.

Pairing reduced observed segment visits from 48 to 24 on forward and from 64 to 32 during backward. CE calls fell from 48 to 40 on forward and from 112 to 92 during backward. These reductions exactly match the eight and 20 empty serial calls. The 9,244 forward and 21,560 backward target visits stayed unchanged. Counting Python calls cannot establish speed or memory fit.

This test covers one generated distribution, one fresh update and one CPU build. It supplies no GPU throughput, real-rank communication, memory, training loss or restart evidence. A future candidate would need its own numerical policy, full-size profiling, distributed replay and development checks before use.

## Reproduction

From `experiments/icml2027` with matching PyTorch and one CPU thread, run the synthetic tests and compare a fresh report to the recorded result.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s stream_pair/tests
python -B -m stream_pair | cmp - stream_pair/cpu.json
```
