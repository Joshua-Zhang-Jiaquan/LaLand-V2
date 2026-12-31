# Matched 131K histories at three stages

[Questions fixed before the 262K endpoints](DESIGN.md) · [Source of promotion decisions](../cycle_four_audit/README.md) · [Comparison during one training width](../within_width/README.md)

Compare a fixed set of development predictions from the 65K, 131K and 262K gates. On the same targets, a change in the 131K loss can reflect the model's general learning. Subtract the change seen at 4K to isolate the change in the measured value of longer input. Compare this change between F2 and F1, and separately between H2 and H1. The additional query and an extra iterative state update are different mechanisms. The comparisons here concern querying.

The analyzer consumes existing gate reports only. It verifies public checkpoint histories and the per-reader decisions including both mandatory 131K probes. It uses the constructed development release to check each crop and suffix. No model, optimizer or additional inference is needed. At step 11,778 there is no extra 131K measurement. Do not substitute earlier weights to extend this panel.

## Reproduction

Run from `experiments/icml2027` with the original dependencies. The generated checks cover the shared draws, simultaneous band, interaction sign, first-position reconstruction, revision transitions, panel alignment and missing controls.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s fixed_131/tests -v
~~~

For a private replay, use the original reviewed development release. Pass an independently recorded SHA256 of each [boundary receipt](../boundary_snapshot/README.md) followed by the verified decision chain at that step. Supply the pairs in step order from 10,882, then 11,394 and finally 11,650, omitting the final group for the interim. Within each step use F1, F2, H1, H2 in that order. The command takes 16 pins for the interim or 24 for the final reading. The analyzer prints an aggregate only.

~~~sh
python -B -m fixed_131 --root "$ROUND_FOUR" --pilot "$PILOT" --step "$STOP" \
  --pins "${PINS[@]}" > "$NEW_PRIVATE_SUMMARY"
~~~

For each comparison the summaries in `changes` give positive values for a reduction in NLL or an increase in the advantage of longer context. The three revision states appear in the order latest, stale and other. Rows refer to the old checkpoint and columns to the later checkpoint. Separate 65K-to-131K and 131K-to-262K comparisons use only checkpoints with both scores, each with its own weights. They describe different length intervals.
