# Does the one-read result survive the sparse predictor?

Registered on January 1, 2027 before capturing new per-token terms for
the one-read models. Two observations motivate this development check.
[F2 with one query](../first_read/TABLES.md) beat F1 at matched inference
depth on native 16K inputs. The [adaptive index](../ordinary_backoff/TABLES.md)
improved F2 predictions at two reads. Some of that improvement may remove
the same repeat errors that two-query training addressed. Test their
combination directly.

## Matched predictors

Keep the original F1 and F2 step 11,778 weights (10B positions, seed 42).
Use one CPU thread, the historical BF16 inference path and the original
trained pointer on all three. The only change for the middle model is
the [existing conversion](../first_read/score.py).

| Symbol | Training queries | Inference queries | Weights |
|---|---:|---:|---|
| O | 1 | 1 | F1 |
| B | 2 | 1 | F2 |
| L | 2 | 2 | F2 |

Require the 256 original development rows in order, their private archives
and the same 16-source exclusion as in the [paired index comparison](../ordinary_backoff/DESIGN.md).
Verify the new native per-token scores against the corresponding archived
4K per-document FP32 reductions. Score all 60 retained documents per domain
and all 256 targets per document using the same ordered pairs. No fitting,
threshold search, new slices or use of sealed data.

All neural models see 3,840 preceding IDs plus the already accepted target
IDs. Score each prediction before adding the next ID. Reuse identical
four-key postings and shorter fallback lists across models at a given
history. Run the adaptive predictor separately on each model's own
probabilities, always resetting at the start of the target suffix. Recompute
native 4K, adaptive 4K and adaptive 16K. The longer index sees an additional
12,288 IDs. Require agreement with the already published two-read controls
and repeat the complete calculation from the saved inputs.

## Two decisions on adaptive 16K

Retain the [original inference margin](../first_read/DESIGN.md) and
one-sided family adjustment. Within each domain resample 30 whole pairs
with replacement, keeping each pair and all methods together. Use the
[ordinary panel weights](../ordinary_backoff/stats.py), 10,000 common
draws with PCG64 seed 42. For each draw compute the three mean losses
in nats per target, then form ratios. Use linear sample quantiles.

1. For an equal-read advantage, the 2.5th percentile of
   `100 (O − B) / O` must be strictly positive.
2. For acceptable loss at one read, the 97.5th percentile of
   `100 (B − L) / L` must stay strictly below 0.10%.

Both must pass. A pointwise 95% interval also displays each opposite
endpoint. Test neither condition if a denominator is nonpositive or the
comparison has zero estimated variation. A failed margin cannot prove a
benefit from the second query.

Report the three absolute loss differences, per-domain means, pair signs
and relative changes on all three histories. As a descriptive decomposition,
split the equal-read effect on adaptive 16K between target IDs receiving
a direct vote and those receiving none, repeating the [earlier definition](../repeat_contribution/README.md).
Divide each contribution by all 61,440 targets and check their sum. The
answer-dependent split cannot select a predictor. Keep token IDs, per-row
losses and the identity mapping private.

A pass would support using one read for **these weights on this panel**.
The training runs differ in computation and learned parameters. A pass
cannot isolate why one trained better, certify a speedup, establish a
long-range mechanism or support promotion to confirmation.
