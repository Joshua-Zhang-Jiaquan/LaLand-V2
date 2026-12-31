# CPU preparation for wider predictive-state rows

This opt-in adapter extends [state_joint](../state_joint) to the three multi-group 200m shapes for P1, P2, D1 and D2. It reuses the same student class, precomputed targets, causal layout, group sums, segment checkpointing, row cast, direct vocabulary derivative and empty-tile rule. No trainer, admission or qualification path imports this prototype.

## Shape checks

Use `state_scale.describe("D2", 524288)` for a metadata-only check. The 200m dimensions below come from the registered model and [stream geometry](../stream_outer/geometry.py). Each segment has 4,096 positions, each group 16 segments and each CE tile at most 256 targets.

| Positions | Segments | Groups | Ordinary CE tiles per pass |
|---:|---:|---:|---:|
| 131,072 | 32 | 2 | 512 |
| 262,144 | 64 | 4 | 1,024 |
| 524,288 | 128 | 8 | 2,048 |

Each student expects a 640-wide frozen teacher and a 248,320 × 256 master table with 248,070 active rows. A single maximum FP32 logit tile would occupy 242.26 MiB. Multiple allocations can coexist, including retained activations and snapshots at segment boundaries. Keep the [tile](../state_tile) and reduction order fixed in any later hardware study.

## Interface and limits

`make(arm)` defaults to a tiny CPU model. Explicit `size="200m"` constructs real weights and can require substantial memory. For the wider rows, `inputs(bundle, begin, indices, step, device, recipe)` requires one CPU row and the matching registered state recipe, stage and horizon. The returned plan binds the seed and arm to the original row tensors. Use one `row_scope(net)` for the entire forward and backward, uncached BF16 autocast in forward, and the original detached teacher, seeds and global denominators. Packed policies and other sizes, widths, tile sizes or devices are outside the prototype.

From `experiments/icml2027` run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_scale/tests -v
```

The [tests](tests/test_scale.py) execute only generated tiny models at 256 and 288 positions. They compare directly with state_joint through two optimizer updates, a strict in-memory restart, ordinary and linked targets, replay order, loss, gradients, clipping, AdamW and the recorded CPU operation counts. The [full row checks](tests/test_rows.py) use generated IDs and masks at all three long widths. They compare the plans to the native input builder for every row assigned to each of eight simulated ranks. The 192 rows cover all four students, including zero-label ranks, a 257-target span, segment and group crossings and the final position. All 14,336 segment plans match native target positions in both orders. These checks allocate neither full model weights nor vocabulary logits. Full-size numerical parity, multiple full CE tiles per segment, memory capacity, throughput and distributed behavior remain unverified. The existing vocabulary derivative is CPU-only.
