# Keep a bounded reader's final scores independent of neighboring lists

[Primary design](../sketch_trial/DESIGN.md) · [Fixed-weight comparison](../sketch_intervention/DESIGN.md) · [Original probability law](../sketch_law/README.md)

## Why a replay was necessary

The first run stopped at zero-based document 33, before any panel summary. Identical retrieved positions and features produced a log-normalizer difference of 1.6653 × 10⁻¹⁶ between the placebo and revised addresses scored by the F head. The winning word stayed the same. The [existing equality check](../sketch_intervention/__init__.py) caught the difference.

A generated 16K example reproduces the issue with a single changed address bit on the penultimate row. It changes the packed batch from 11,527 to 11,530 candidates. The last row has the same 45 candidates. On the original one-thread NumPy 1.26.4 build, the last matrix-vector product used different rounding at the batch tail. This can affect both the normalizer and observed loss. The regression test requires identical predictions after the repair, regardless of whether the local BLAS library exhibits this rounding behavior.

## Replay rule fixed before restarting

1. Keep frozen training coefficients, calibration, selection of 64 histories, all groups, masks, token budgets and intervals. Keep the original L and S predictions, including S for address generation. Leave [the trained law](../sketch_law/__init__.py), original protocol and original audit in place.
2. Recompute **all 64 documents from the beginning**. In every primary, crossed, cropped and prefix comparison using the final F or R weights, accumulate each candidate's 40 products in increasing feature order with separate FP64 multiplies and additions. Pad only the workspace for tanh and exp. Exclude every padding slot from normalization, retrieval and scoring. Use the original probability law, including any mass repair and the winner tie break.
3. Recompute the original law alongside the replacement for each primary F and R forecast, all six fixed-weight second-address paths and the two cropped second-address paths. Require exact winning words, hits and clipping decisions and absolute differences no larger than 10⁻¹² for logit adjustments, listed and residual probabilities, scales, log normalizers and observed losses. Preserve both primary measurements for a numerical comparison. For the interrupted prefix also verify the original four primary paths byte for byte against the saved records.
4. Keep the original [crossed checks](../sketch_intervention/DESIGN.md) unchanged. This includes bitwise L, S, FF and RR loss and hit agreement with the corresponding recomputed primary outputs. Additionally require identical candidate counts, IDs, feature bytes, native log probabilities and all output fields for **every** identical-posting comparison of F, R and P at fixed weights. Any failure stops the run.
5. Preserve all seven primary comparisons, thirteen secondary effects and the original thresholds. No pooling of old and replacement records. The [previous CPU timings](../sketch_cost/README.md) describe the original timed implementations. The verification wrapper also computes the original scores and is outside those clocks.

## Generated checks

From `experiments/icml2027` in the same numerical environment run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s sketch_layout/tests -v
```

For an authenticated document call `sketch_layout.measure(words, states, trace, transform, weights)`. It returns the prefix audit, primary predictions and controls, crossed outputs and numerical proof. Publish aggregate counters and maximum errors only. The adapter uses private function copies. It does not edit other modules or retrain the heads.
