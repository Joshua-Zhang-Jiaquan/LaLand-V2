# Which change helps more, hierarchy or a second read?

[Matched estimates](TABLES.md) · [Training design](../cycle_four/README.md) · [Paired comparisons](../within_width/README.md)

## Final stage at 524,288 positions

H/L gained **17.5 percentage points** on revised answers averaged over read counts. A second read gained 7.5 points averaged over layouts. Their difference of 10 points [−5, +25] equals the H1 versus F2 contrast. The [literal control](../literal_control/README.md) answers all 40 revisions from the last 4K because the new record is local. We still need revisions that require a distant record.

F2 saved **0.24387** nats per packed target over H1 [0.19530, 0.29108]. The same readers already differed by 0.22521 on their 4K views. The [interaction analysis](../reader_interaction/README.md) estimates how the second read behaved within each layout.

## Prior stage at 262,144 positions

At step 11,650, switching to H/L improved latest-answer accuracy by **15 percentage points** on average across read counts. Adding a read improved it by **10 points** on average across architectures. The difference of +5 points has a paired interval from −12.5 to +22.5. English favored H1 by three answers and Chinese favored F2 by one. The same readers had an eleven-answer gap on the [fixed 131K probe](../fixed_131/FINAL.md). Prompt placement and background change with width. A narrower gap on the native panel cannot establish a learning trend.

On the packed language task, F2 beat H1 by **0.23060 nats per target** at 262K. Of that gap, 0.21388 was already present at 4K. Extending the window cost H1 another 0.01672 relative to F2. The second read also had different effects within each architecture. It saved 0.02716 nats for the flat reader and cost 0.07656 for H/L. The average query effect conceals this reversal.

## How the columns work

Each [reader](../window_gain/SUMMARY.md) has the same parameter count and exposure at a given endpoint. F denotes flat, H denotes H/L and 1 or 2 counts queries. The second read updates the first estimate from a changed query over the same evidence. These are separately trained readers with seed 42. The comparison holds training positions fixed. It provides no estimate at equal latency or equal GPU cost.

Orient every outcome so higher is better. Use latest accuracy, negative packed NLL, negative 4K NLL and context gain (4K NLL minus full NLL). Full NLL saved equals 4K NLL saved plus extra window gain, before rounding.

- Architecture effect A averages H1 − F1 and H2 − F2.
- Query effect Q averages F2 − F1 and H2 − H1.
- Subtracting gives **A − Q = H1 − F2** for every row and therefore every shared bootstrap draw. This allows direct use of the published paired interval. The interaction would compare the two within-architecture query effects.

The [paired estimates](../within_width/metrics.py) resample 20 whole English and 20 whole Chinese rows within language in 10,000 draws. The 40 injected revision trials and 40 packed continuations are separate tasks. Revision places newer evidence near the query. Success does not imply retrieving that value hundreds of thousands of positions away. The continuations share their final 256 targets between crops. Cases match across arms within width. Across widths the suffixes recur and the injected cases change. Do not pool steps as independent samples.

Intervals are exploratory, pointwise 95% percentiles for H1 − F2. They omit seed variation and adjustment for multiple outcomes and repeated inspections. The aggregate inputs lack joint draws to construct paired intervals for A, Q or their interaction. No new inference, evaluation, selection or access to sealed material is involved.

## Reproduction

From `experiments/icml2027` run the following with a standard Python installation.

~~~sh
WINDOW_SHA256=c857979a45f67b4481f128c1c52814d31277ed89f51447bf7937975bd0d67776
WITHIN_SHA256=23ca5bcf215b0d72264bf07d9a9b80f01e761390e5083dbdf0033bc1a002439d
python -BS -m read_factorial.table --window-11778 "$WINDOW_SHA256" --within-11778 "$WITHIN_SHA256" | cmp - read_factorial/TABLES.md
python -BS -m unittest discover -s read_factorial/tests
~~~

The [generator](table.py) verifies pinned window and paired tables, their checkpoint and panel commitments, the four reader means and the paired contrast. The default now includes all four stages. Supply both independent hashes to check the archived 11,778 inputs against your own review.

~~~sh
python -BS -m read_factorial.table --window-11778 "$WINDOW_SHA256" --within-11778 "$WITHIN_SHA256"
~~~
