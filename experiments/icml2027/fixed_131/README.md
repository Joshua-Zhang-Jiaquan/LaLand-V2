# Matched 131K histories at three stages

## After the 262K stage

At [step 11,650](FINAL.md), F2's mean 131K loss was 4.48994 versus 4.47043 on the same targets with 4K. All four readers retained a penalty. For F2 the penalty decreased by 0.00315 nats per target over the two longer stages. The simultaneous interval [−0.00833, +0.01464] includes zero. Relative to F1 the estimated improvement was −0.00060 [−0.01208, +0.01089]. These comparisons do not establish that two queries increased the value of the older tokens.

To reproduce the last panel from public records, run the following from `experiments/icml2027`.

~~~sh
python -B -m fixed_131.table --step 11650 \
    --sha256 1db191fa275bcc25edc154e6cd0fae42225960d440bdfd85560bd1256365b26e | cmp - fixed_131/FINAL.md
~~~

[Questions fixed before the 262K endpoints](DESIGN.md) · [Source of promotion decisions](../cycle_four_audit/README.md) · [Comparison during one training width](../within_width/README.md)

Compare a fixed set of development predictions from the 65K, 131K and 262K gates. On the same targets, a change in the 131K loss can reflect the model's general learning. Subtract the change seen at 4K to isolate the change in the measured value of longer input. Compare this change between F2 and F1, and separately between H2 and H1. The additional query and an extra iterative state update are different mechanisms. The comparisons here concern querying.

The analyzer consumes existing gate reports only. It verifies public checkpoint histories and the per-reader decisions including both mandatory 131K probes. It uses the constructed development release to check each crop and suffix. No model, optimizer or additional inference is needed. At step 11,778 there is no extra 131K measurement. Do not substitute earlier weights to extend this panel.

## Interim result through step 11,394

The [matched panel](TABLES.md) shows higher loss on full 131K histories for all four models, both before and after the 131K stage. F2's full-input penalty changed from 0.02266 to 0.02241 nats per target. At the later point, the advantage of the first slot in each block (+0.01850) did not compensate for the remaining 31 slots (−0.02373).

The gain from seeing 131K instead of 4K improved by 0.00025 for F2. Its extra change relative to F1 was −0.00016 with a simultaneous 95% band of [−0.01166, 0.01134]. The corresponding H2 versus H1 estimate, −0.00954, excluded zero pointwise but included zero in the simultaneous band. There is no reliable evidence that a second query learned to make better use of these older tokens.

The four contrasts in each family use the same paired histories at each length. The same examples were scored at step 11,650 using the additional 131K report. These measurements are exploratory. Continued training also increases total exposure.

## Reproduction

Run from `experiments/icml2027` with the original dependencies. The generated checks cover the shared draws, simultaneous band, interaction sign, first-position reconstruction, revision transitions, panel alignment and missing controls.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s fixed_131/tests -v
~~~

The public verifier checks the archived measurements without the training mount.

~~~sh
python -B -m fixed_131.table --step 11394 \
    --sha256 8460acda1985f0a23f3fecb0f456c8d8db1373ef052a8d3458025bc6706f21cc | cmp - fixed_131/TABLES.md
~~~

For a private replay, use the original reviewed development release. Pass an independently recorded SHA256 of each [boundary receipt](../boundary_snapshot/README.md) followed by the verified decision chain at that step. Supply the pairs in step order from 10,882, then 11,394 and finally 11,650, omitting the final group for the interim. Within each step use F1, F2, H1, H2 in that order. The command takes 16 pins for the interim or 24 for the final reading. The analyzer prints an aggregate only.

~~~sh
python -B -m fixed_131 --root "$ROUND_FOUR" --pilot "$PILOT" --step "$STOP" \
  --pins "${PINS[@]}" > "$NEW_PRIVATE_SUMMARY"
~~~

For each comparison the summaries in `changes` give positive values for a reduction in NLL or an increase in the advantage of longer context. The three revision states appear in the order latest, stale and other. Rows refer to the old checkpoint and columns to the later checkpoint. Separate 65K-to-131K and 131K-to-262K comparisons use only checkpoints with both scores, each with its own weights. They describe different length intervals.
