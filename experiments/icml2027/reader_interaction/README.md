# How the second query interacts with H/L

[Matched estimates](TABLES.md) · [Design](DESIGN.md) · [Factor means](../read_factorial/README.md)

## At 10B training positions

On [the same ordinary documents](evidence/step-11778.json), a second read saved **0.01506** nats per target in the flat model and cost **0.08302** in H/L. The H/L effect minus the flat effect was −0.09808 [−0.11903, −0.07713]. At 4K the same contrast was −0.09831. Its change with an extra 12K was +0.00023 [−0.00394, +0.00439].

On the packed histories the corresponding interaction was −0.09533 [−0.15371, −0.03694] at 524K. The change from 4K was −0.00151 [−0.01356, +0.01055]. Query count and layout matter for prediction, but the evidence for a change with length remains weak. The [design](DESIGN.md) was written with three final readers already observed. These comparisons are exploratory.

## Earlier checkpoints

After 262K training, the second read saved **0.01436** nats per target on
ordinary 16K text in the flat reader. It cost **0.08564** in H/L. The paired
interaction was −0.10000 [−0.12153, −0.07847]. The same ordering was present
after 65K and 131K training. The documents recur across checkpoints, so these
are repeated observations of the same training streams.

The 4K interaction was already −0.10099. The extra change on extending the
ordinary prefix to 16K was +0.00099 [−0.00338, +0.00536]. For packed histories
the change on extending from 4K to 262K was −0.00166 [−0.01354, +0.01022].
On revision the interaction was +5.0 percentage points [−24.0, +34.0].
These data distinguish the two designs on loss but leave their differential
use of distant context unresolved. The [fixed-weight comparison](../endpoint_correction/README.md)
asks what happens during inference.

## Reproduction

Set `OUTPUT` to a local directory. From `experiments/icml2027` run the public
checks and synthetic tests with one CPU thread. The HTML contains eight
selectable outcomes and works offline. The [public checker](checks.py) recomputes every point estimate
from the four earlier averages, verifies the interval construction from
reported dispersion and compares all 16 marginal intervals for simple query
effects to earlier paired work at each stage. A fresh bootstrap requires the
private development records. The synthetic tests compare every contrast
and both interval types with direct index resampling.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s reader_interaction/tests
python -BS -m reader_interaction.table | cmp - reader_interaction/TABLES.md
python -BS -m reader_interaction.display > "$OUTPUT/reader-effects.html"
```

To regenerate inside the approved development environment, supply the same
`ROUND` root as [within_width](../within_width/README.md), the stage-end
`STEP`, and the two reviewed hashes in the aggregate's `sources` object.
This reads four original development reports. It runs no model. Perform a
second independent replay before accepting the bytes.

```sh
python -B -m reader_interaction --root "$ROUND" --step "$STEP" \
  --windows "$WINDOW_GAIN" --within "$WITHIN_WIDTH" | \
  cmp - "reader_interaction/evidence/step-$STEP.json"
```
