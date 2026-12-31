# Matched cost on the 131K stage

[Registered analysis](DESIGN.md) · [Ordinary evidence](../wide_language/README.md) · [Earlier 65K analysis](../cost_language/DESIGN.md)

## Primary comparison at step 11,264

**F2 had lower loss than both observed F1 controls at the primary checkpoint.** F2 used 1.27% more optimizer time at equal positions. At equal estimated optimizer time, its ordinary 16K loss was lower by [0.01646 nats per target](TABLES.md) [0.00961, 0.02322]. The interpolation gives 15.7% weight to the later F1 checkpoint. Even granting F1 all 128 further updates, F2 retained an observed advantage of 0.01160 [0.00315, 0.01980]. At the interim checkpoint this stronger comparison had been inconclusive.

The estimated **additional** benefit for F2 of extending the ordinary input from 4K to 16K was only 0.00079 [−0.00110, 0.00259]. F2 therefore has evidence of better ordinary prediction at this cost. Whether that improvement comes from using more context remains unresolved.

H2 used 1.75% more optimizer time than H1 at equal positions and trailed H1 by an estimated 0.08950 nats at equal time. Both observed controls also favored H1. Including internal trainer overhead preserves both comparisons. The 95% intervals condition on a single training seed and on the observed clocks. They do not address variation across training runs or estimate inference cost.

## Interim comparison at step 11,136

F2 used 114.07 optimizer H100-hours against F1's 112.80 at the same 7.31B positions. At matched optimizer time the [estimated F2 advantage](TABLES.md) was **0.01215 nats** [0.00508, 0.01920] on ordinary 16K text. The estimate uses 12.8% weight on the later F1 observation. At that actual observation F2 trailed by 0.00202 nats, with an interval spanning zero. The direction therefore depends on how we compare the intervening trajectory.

H2 used 1.78% more optimizer time than H1 at equal positions. The estimated H2 loss at equal cost was 0.09077 nats higher. Although H2 gained more than H1 from extending the input to 16K, its absolute 16K loss was higher at both observed controls. The trainer clock gives the same qualitative conclusions for both pairs.

Both estimates use the same 256 development documents. Step 11,392 supplied the later control for the primary comparison. The [method](DESIGN.md) was registered before the complete observations became available.

## Reproduction

The public table verifies all input digests. It checks the brackets, clock weights, mean effects and four domain means against independently published ordinary scores. Recomputing the bootstrap intervals requires the private paired observations.

~~~sh
python -BS wide_clock/table.py | cmp - wide_clock/TABLES.md
~~~

From `experiments/icml2027`, use the same NumPy environment as the original
development reports. The unit tests use generated inputs only.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -W error -m unittest discover -s wide_clock/tests -v
python -B -m wide_clock.run --root "$ROUND_FOUR" --step 11136
python -B -m wide_clock.run --root "$ROUND_FOUR" --step 11264
~~~

The last two commands require the original training records and the matching
four-reader `all-STEP.json` aggregates in `wide_language/pins.json` starting
at 11,008. Each selected checkpoint is replayed against its authenticated
metadata and scores. The original receipt suffices for a rotated binary under
the [ordinary save protocol](../wide_save/README.md). An incomplete target
cohort stops the analysis. If only a later control is missing, rerun after the
next complete aggregate appears. An endpoint may remain unbracketed even at
the last ordinary save.

Each reader's clock includes the current update. Prefix checks cover the
16K alignment step, the retained 9,728 interruption record, the 8,954, 10,882
and 11,002 boundary segments and their sidecars. The 10,882 interval hash
covers the successful replay after 9,728. Only saved updates count toward
optimizer time. Trainer time is the recorded cumulative value and may include
overhead and time spent on interrupted work. The output pins each training
prefix through the ordinary save. It excludes later records.

Under `results.F` and `results.H`, compare `credited_hours` (optimizer) with
`trainer_hours` (sensitivity). Within each, `effects.same` gives the observed
equal-position contrast. When bracketed, `before` and `after` fix the corrected
reader and compare it against each observed control. `interpolated` uses
the recorded `later_weight` on the later control per document. A positive
`long` favors the corrected reader at 16K. The `context` contrast is its
additional 4K-to-16K gain. The `first_` terms score only the first slot
in each block. The two decision flags apply only to 16K NLL. Neither training
clock measures inference efficiency.
