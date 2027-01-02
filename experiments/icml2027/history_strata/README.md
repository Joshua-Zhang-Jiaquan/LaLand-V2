# Repeat gains and the price of unseen words

[Detailed results](TABLES.md) · [Grouping rules](DESIGN.md) · [Reader definitions](../context_trial/README.md) · [Matched training comparison](../relay_pair/README.md)

**Most of the improvement comes from familiar words that the short input also contains.** Against calibrated copy at 16K, the full contextual reader gained 0.400720 nats per token. Previous occurrences inside the 4K crop account for +0.429192 nats. Tokens that appeared only in the earlier part of the prompt contribute +0.014654. Words absent from the accepted history cost 0.043126. These are contributions to the mean over all 16,384 targets. Rounding can change the last digit.

| Previous occurrence | Targets | Loss gain within group | Corrected | Regressed |
|---|---:|---:|---:|---:|
| Only before the 4K boundary | 970 | +0.247517 | 22 | 25 |
| Within the retained prompt | 5,323 | +0.648809 | 414 | 170 |
| Earlier in the scored suffix | 8,851 | +0.404279 | 814 | 333 |
| Never in this prefix | 1,240 | −0.569822 | 4 | 13 |

On early-only targets the model assigned higher probability to the true ID on average in log space. It made three fewer correct top-one predictions. Many such words might be predicted without the older history. This split alone cannot establish more precise remote recall. On unseen words the loss penalty warrants a separate [probability calibration check](../mass_feedback/DESIGN.md).

Holding the neural model at 16K and increasing only the lookup from 4K to 16K improved calibrated loss by 0.079518 nats overall. Even recent repeats benefited. More observations of a recent word, different alternatives and the adaptive weighting history can all matter. The simultaneous interval for the early-only contribution in that lookup comparison includes zero.

## Keep the training comparison separate

At step 2,048 the trained Credit reader's gap from the offline contextual reference was larger in the 32 documents with more early-only targets. The gap was 0.056321 nats versus 0.039507 in the other 32. The trained measurements are available only as document averages. The split is retrospective and the documents differ in other ways. This comparison leaves the source of Credit's loss gap unresolved.

## Reproduction

The replay consumes private next-token score archives for the frozen readers, the pinned development inputs and GPU document summaries. It authenticates the ordered score receipts, verifies the prior paired aggregate and checks all identities before aggregation. The kept prompt always starts at position 12,288 of the 16K view. The suffix starts at 16,128. The classifier looks up the previous occurrence **before** accepting the current ID. No forecast is changed.

Run in the experiment directory with NumPy available. The first command regenerates the paired analysis and compares it with the fixed step 2,048 summary. The second and third commands work with the published aggregate alone.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m history_strata.replay "$SCREEN" "$FROZEN" 2048 \
  "$PAIRED_JSON" eb26b570e71f3429e277a178d07c898118f1733fdd5f23dac3658cc3ce748e90 \
  | cmp - history_strata/result.json
python -B -m history_strata.table history_strata/result.json \
  637525cac0577434aa34e308a0dd3bdc8bfa0c4e061d9e83dc91d735fc68c94c \
  | cmp - history_strata/TABLES.md
python -B -m unittest discover -s history_strata/tests -v
```

Two reductions yielded the same result. All uncertainty is conditional on one trained seed and 64 development texts. No held-out benchmark outcomes entered this analysis.
