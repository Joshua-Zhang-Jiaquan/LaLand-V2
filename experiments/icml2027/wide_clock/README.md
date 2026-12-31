# Matched cost on the 131K stage

[Registered analysis](DESIGN.md) · [Ordinary evidence](../wide_language/README.md) · [Earlier 65K analysis](../cost_language/DESIGN.md)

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
