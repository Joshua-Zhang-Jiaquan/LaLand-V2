# Cross-entropy tile size in predictive-state students

Doubling the tile from 256 to 512 kept all recorded logits and per-row objectives identical on this generated CPU batch. Each student had one tied-table coordinate change sign in its full gradient and one in its first AdamW update. **The optimizer trajectories are already different after one update.** This is a numerical sensitivity check with one initialization, without a training or throughput recommendation.

| Student | Tile change | Gradient relative L2 | Gradient cosine | Max gradient difference | Update relative L2 | Tied-table update relative L2 |
|---|---|---:|---:|---:|---:|---:|
| D2 | 128 → 256 | 4.144e−5 | 0.99999999914 | 6.134e−5 | 0.8120% | 4.625% |
| D2 | 256 → 512 | 5.075e−5 | 0.99999999871 | 6.155e−5 | 0.7685% | 4.378% |
| P2 | 128 → 256 | 4.549e−5 | 0.99999999897 | 7.639e−5 | 0.0177% | 0.103% |
| P2 | 256 → 512 | 5.412e−5 | 0.99999999854 | 6.109e−5 | 0.7933% | 4.608% |

Relative L2 divides the norm of the difference by the smaller-tile run's vector norm. Gradient columns use the batch before clipping. Updates use the parameter displacement after clipping at 1 and a single unfused AdamW step with fresh moments. The largest absolute displacement differences for 256 → 512 were 8.081e−6 and 8.507e−6 for D2 and P2. The [checked summary](summary.json) includes signs, norm ratios, clipping and moment comparisons.

## Matched inputs and arithmetic

The [existing fixture](../state_empty/) has 64 positions per segment, already below the default 256 targets per tile. Local bindings retain the student, teacher objective, aligned copy head, one cast per row, direct padding and empty-tile rule. Only this generated control accepts cuts of 512, 512 and 32 positions, two cuts per group. The cuts stay fixed across all tile settings. There are three ordinary rows followed by a sparse row with 8, 0 and 3 targets per cut. The fixed seeds for inputs, frozen teacher and student are 44, 173 and 42. We include repeated IDs to stress accumulation.

Across the ordinary rows, original projections, replays and padded table derivatives each fell from 27 to 15 to 9. Sparse counts stayed at 3, 3 and 2 respectively for every tile size. Sparse logits, losses and gradients matched exactly. We record the ordinary accumulated gradient, capture the last row contribution before accumulation and verify their sum against every parameter's combined gradient.

A BF16 matrix product rounds each tile's vocabulary derivative before the fresh FP32 padding operation. To isolate these roundings we sum observed BF16 products in FP64, verify the forward features in target order, then compare with one BF16 product over the entire row and an FP64 product of those same BF16 operands. The ordinary relative differences against the whole-row BF16 product were 0.244% → 0.192% for D2 and 0.212% → 0.221% for P2 at 256 → 512. This diagnostic stacks the three rows and isolates the vocabulary output contribution. The actual tied-table gradient also includes input embeddings and FP32 accumulation. A single BF16 product is itself rounded.

## Conditional 200M dimensions

With 12 ordinary and four sparse rows, 4,096 positions per cut, groups of 16 and one segment replay, each ordinary cut saves eight calls in each of forward, replay and table backward. Sixteen short answers occupy 1–16 cuts per sparse row under the [existing assumptions](../state_empty/bounds.py). Empty cuts still project on both visits. At 524,288 positions, per-pass projections fall from 25,088 to 12,800 and table derivatives from 24,580–24,640 to 12,292–12,352. Target counts and nominal vocabulary arithmetic stay fixed. One full FP32 logit tensor grows from 242.3 to 484.5 MiB, with BF16 half that size. Several tensors may coexist. Neither peak memory nor speed was measured. The generated results give no hardware, distributed, convergence or promotion evidence.

## Reproduction

From `experiments/icml2027`, run on one CPU thread. The exact summary check is specific to the recorded PyTorch build and CPU arithmetic. Other backends can differ in reductions and visit order.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_tile/tests -v
python -B -m state_tile.probe | cmp - state_tile/summary.json
```
