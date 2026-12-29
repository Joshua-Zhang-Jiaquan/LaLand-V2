# Does frequency outside the retrieved pages help copying?

The [placement limit](../placement_bound/README.md) leaves an opening for cheap prefix statistics. Token counts can stay fixed under a local permutation yet attach different values to the IDs occupying a position. Test their predictive value on **unaltered** text and linked answers. Do not train on shifts or build a displacement classifier.

## Controls and information

Keep the existing protected pair, support selector, FP32 ID reader, four active slots per 32-token block and half-strength mixture. No extra archive lookup. Use the same [FIT and OUT training roles](../signature_gate/DESIGN.md). Calibration for the pre-existing lookup gate is frozen. Check all three role commitments and zero source overlap. Use only 16,384-position packed rows. The OUT packet has been examined in previous exploratory studies. This follow-up cannot nominate a candidate or support confirmation, generalization or a long-context claim.

Use one exact unsigned 32-bit counter per vocabulary ID, initially zero at each new packed row. At a block boundary include only the clean prefix strictly before that block. Subtract occurrences on the visible query page and both valid raw historical pages, once each, for the feature lookup. This gives C(x), the number of earlier occurrences outside the three pages. Exclude the same pages even when support drops the second historical page. Do not remove any ID globally, reset at each block or admit the scored block early.

The incremental state takes 992,280 bytes at vocabulary size 248,070. Each completed block adds 32 increments. The address adjustment adds at most 32 reads from that table, plus local multiplicity accounting. The shared count-based fallback is a normalized vocabulary distribution. Computing an individual likelihood needs the count of the scored ID. A full distribution or sampling may have additional costs. Do not treat tensor size as allocator usage.

## Estimator fixed before measurement

For every active output slot multiply each nonzero address weight for candidate x by (1+C(x)) raised to a common exponent θ. Renormalize independently within each retained page and slot, preserving that page's original mass, zero lanes and the vocabulary fallback. Pool duplicates as usual. Compute NLL in FP64 using the original normalization for FP32 roundoff. For top-ID decisions cast the tilted raw weights to FP32 and preserve the original fallback threshold and distinct-ID tie rule. For θ=0 reuse the original values exactly.

Give every condition the same lexical fallback b(x) = (C(x) + 1/V)/(N + 1), where N is the number of prefix positions left after page exclusion and V is 248,070. The predictor for each active slot is

```text
q(x) = (1 − 0.5 M) b(x) + 0.5 A(x)
```

Here M sums all address mass and A(x) sums only mass on ID x. All 28 inactive slots use b alone. Predictions condition once at the clean block boundary. This is a lexical proxy for a blocked predictor. It cannot give neural checkpoint loss or autoregressive perplexity.

Fit the true-count exponent and an independent control exponent on ordinary FIT rows in part-01025. Minimize mean suffix NLL over the ordered grid 0, −0.5, +0.5, −1, +1. Break exact ties by the first entry. Evaluate the unmodified reader as a third arm. For the control shuffle C values uniformly across distinct retained IDs within a block, in first-appearance order. Preserve duplicate sharing and never shuffle b. Use NumPy PCG64 with seed 25091 on FIT, 25092 on ordinary OUT and 25093 on linked OUT. Consume one permutation per block in document and query order. Do not change the exponents after seeing OUT.

## Measurement and rule for further investigation

* Use all 3,072 ordinary rows per packet. Predict the final 256 tokens in eight consecutive 32-token blocks. Fit both exponents twice independently and require byte identity before opening OUT for this study.
* On part-06401 compare the fixed predictor with true counts to both controls. Primary outcome is the paired change in natural-log loss per **all** suffix tokens. Include active, inactive and pooled denominators and the fallback-only result. Resample whole packed rows with 10,000 common draws using PCG64 seed 25094, percentile endpoints 2.5 and 97.5 with linear interpolation. These intervals describe within-packet variation only.
* On all 16,384 linked OUT questions compare original-target recovery with the unmodified and negative-control arms. Separately compare accepted correct and accepted wrong under the original frozen signature lookup, recomputing four-proposal eligibility. Report task cuts and first queries. Recheck the original counts. Query order and answer widths may enter scoring only.
* Require both upper 95% limits below zero, no decline in total ungated exact or accepted exact versus the original, and no increase in wrong acceptances before recommending a separate neural experiment. Publish negative findings as well. No effects on active releases, scheduler, nomination, benchmarks or confirmation.

Test count exclusion by independent recount, prefix extension, row reset, duplicates, missing pages and future mutation. Check the mass rule against a scalar implementation and verify FP32 identity at zero tilt. Repeat full OUT scoring from frozen fits and require byte equality. Publish aggregate counts, estimates, intervals and source commitments only.
