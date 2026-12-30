# What if the last three stages take longer per position?

For the proposed pair of 1B models, **25% more time per position above 65,536 raises the required 16K streamed rate from 24,565 to 28,215 positions/s per eight-H100 node**. Both figures assume two available nodes and a 20% production reserve. The [historical projection](README.md) gives only 13,028 positions/s. All 1B numbers here are scenarios. No transfer speed has been measured.

## Which updates change

The [research model](../architecture/network.py#L509-L516) checkpoints the outer group during training when a row is strictly longer than the segment length times the group size. With [the default settings](../stream_update/README.md), 4,096 × 16 gives 65,536. The 16K stream profile and the entire 65K stage miss that branch. Changing either setting moves the boundary. Other execution policies and control models can follow different paths.

We apply the same extra time once at 131,072, 262,144 and 524,288, including their repeated updates. These widths account for 3,221,225,472 fresh positions per arm, 60% of the four long stages. At a 16K stream rate of `S`, the 25% scenario runs those widths at `S / 1.25`. The 65K rate stays at `S`. The calculation assumes identical rates for both arms and isolates a single change in cost. It does not estimate the actual cost of checkpointing.

## Budget and calendar

The first two numerical columns use the [historical matrix-work approximation](../costing/budget.py) of 69,497 packed and 13,028 streamed positions/s per node, with full precision in the calculation. The last two give the minimum 16K streamed rate that fits both 1,600 H100-hours and 120 wall hours at the assumed packed rate. Rates round up to whole positions/s per node.

| Extra time above 65K | Pair H100-hours | Wall hours, two nodes | Required, one node | Required, two nodes |
|---:|---:|---:|---:|---:|
| 0% | 2,685.43 | 169.45 | 51,405 | 24,565 |
| 10% | 2,822.79 | 178.03 | 54,460 | 26,025 |
| 25% | 3,028.84 | 190.91 | 59,043 | 28,215 |
| 50% | 3,372.25 | 212.37 | 66,681 | 31,865 |

The [calculator](outer_cost.py) uses the [calendar schedule](timeline.py). It charges four serial 16K calibrations before production, two packed and two streamed, each with 121 physical updates. They consume 25.70 H100-hours at the historical estimates. The streamed calibration charge varies with the rate being solved for. Actual transfer accounting uses [the recorded charges](../transfer_training/registration.py).

Each arm consumes 10B fresh positions, including 4,631,035,904 packed positions and a streamed adjustment of 254,976. Five update replays add 16,252,928 physical positions. We use the greater of fresh time divided by 0.8 and physical time including replays. This counts replay only once. Both arms contribute to H100-hours. With two free nodes they overlap after calibration. With one node they run in sequence. The budget sets the two-node minimum and elapsed time sets the one-node minimum.

## How much can packing help?

These two-node minimum rates vary the reserve and packed time. The free-packing limit sets all packed seconds to zero, including packed calibration. Streamed calibration and physical replays remain charged.

| Extra time above 65K | Historical packing, no reserve | Free packing, 20% reserve | Free packing, no reserve |
|---:|---:|---:|---:|
| 0% | 18,630 | 18,819 | 15,134 |
| 10% | 19,737 | 19,937 | 16,033 |
| 25% | 21,396 | 21,615 | 17,381 |
| 50% | 24,163 | 24,411 | 19,629 |

Even at zero extra time, with free packing and no reserve, the historical stream estimate consumes **1,858.63 H100-hours**. The two-node wall time fits at 117.52 hours, while the budget still falls short. The most informative measurements would be each arm's streamed update rate and the change in seconds per position when the outer checkpoint first activates. Queue delays, setup, recovery and development can consume additional time. These projections confer no training eligibility or matched-exposure result.

## Reproduce

From the repository root, use the Python standard library.

```sh
cd experiments/icml2027
python -B -S -m calendar_review.outer_cost
python -B -S -m unittest discover -s calendar_review/tests -p 'test_outer_cost.py'
```

The [tests](tests/test_outer_cost.py) check the zero-penalty case against the original calendar, reconstruct the clocks from each stage's update count and verify both sides of every rounded minimum.
