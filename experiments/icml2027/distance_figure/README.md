# How much did distant text help F2 predict the next token?

![Paired length gains and buffered swap effects on two separate populations](distance-8954.svg)

[Full precision CSV](distance-8954.csv) · [Packed rows](../pointer_posterior/crop/f2-8954.json) · [Training members](../source_far/evidence/step-8954.json)

At step 8,954, F2's linear state carried information from beyond 16K. The buffered intervention increased loss by 0.00446 nats per target through that path. The native reader's estimated gain from extending 16K to 65K on the same 110 members was −0.00103 with an interval spanning zero. Swapping a prefix can harm predictions even when cropping that prefix is competitive.

**A. Length gain on packed development rows.** Each reader scores the same 256 final targets after a fresh 16,384-token crop and with all 65,536 tokens. Circles show the short loss minus the long loss. There are ten reciprocal pairs each in English and Chinese. The primary equal-weight contrast favored 65K in six of 20 pairs. The [full study](../pointer_posterior/crop/README.md) also covers the posterior carried across all 256 predictions.

**B. Length gain and prefix swaps on future training members.** These uninterrupted records came from packets scheduled from step 10,883 onward. They form 55 reciprocal pairs across English, Chinese, math and QA with 16, 7, 16 and 16 pairs respectively. The square shows the native loss change after exchanging the oldest 48,896 tokens and keeping the final 16,640 intact. The diamond subtracts the swap penalty with linear memory off from the penalty with it on. Both arms of that calculation fix the addresses chosen from the 16K crop and disable direct copying. The [original swap](../source_far/BOUNDARY.md) kept only 16,384 tokens and failed its control on one block. A local mixer can read 255 predecessors. Keeping an additional 256 tokens fixed restored exact agreement on all 880 control blocks.

Each interval comes from 10,000 resamples of intact pairs within domain. The SVG rounds each aggregate directly to five decimal places. The primary upper bound of 0.0000246904 displays as +0.00002. The summaries reuse one checkpoint, one seed and two distinct populations. The panels stay separate and serve exploratory analysis only. Model selection, held-out performance and 524K prediction remain outside the scope of this comparison.

## Reproduce

Run from `experiments/icml2027` using Python 3.10 or newer. The first command checks both source digests, the shared model identity, arithmetic and control outcomes, then verifies both files byte for byte. The renderer uses only the standard library.

```sh
python -BS -m distance_figure.render
python -BS -m unittest distance_figure.test_figure
python -BS -m distance_figure.render --render
```
