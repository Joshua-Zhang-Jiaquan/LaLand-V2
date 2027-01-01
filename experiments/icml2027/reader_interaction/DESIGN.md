# Does a second query help both reader architectures?

This is an exploratory analysis of the same seed-42 development records as the
[window comparison](../window_gain/DESIGN.md). The design was written after
seeing the three shorter stages and three of the four 10B outcomes, before the
final H2 checkpoint. It fills the gap in the [aggregate contrasts](../read_factorial/README.md)
by pairing all four readers in each draw. It cannot qualify a model for promotion.

## Comparisons

Use the ends of the 65,536, 131,072, 262,144 and 524,288 training stages, at
steps 10,882, 11,394, 11,650 and 11,778 respectively. Keep the following
panels separate.

| Panel | Whole documents in each stratum | Scores oriented so higher is better |
| --- | --- | --- |
| Ordinary | 64 each in English, Chinese, math and QA | Negative 4K NLL, negative 16K NLL and 4K minus 16K NLL |
| Packed | 20 each in English and Chinese | Negative 4K NLL, negative stage-width NLL and 4K minus stage-width NLL |
| Revision | 20 each in English and Chinese | Latest answer accuracy and one minus stale answer frequency |

Each language comparison scores the same last 256 targets in both crops. A
positive gain means lower loss with the wider crop. In the revision task an
answer can match neither value. Avoiding a stale answer alone does not imply
returning the latest one. The updated value appears close to the request.

The focus is the **interaction on ordinary 16K NLL at 10B positions**, with
window gain used to locate the change. Compute the following contrasts per
case before resampling, with F denoting flat, H denoting H/L and 1 or 2
denoting the query count.

| Quantity | Formula |
| --- | --- |
| Flat second read | F2 − F1 |
| H/L second read | H2 − H1 |
| Architecture | ((H1 − F1) + (H2 − F2)) / 2 |
| Query | ((F2 − F1) + (H2 − H1)) / 2 |
| Interaction | (H2 − H1) − (F2 − F1) |

A negative interaction means the second read helped less or hurt more in H/L.
All four readers trained separately. The contrasts measure the combined
change in learning and inference at equal exposure. The [frozen interventions](../endpoint_correction/DESIGN.md)
address a different question.

## Uncertainty and checks

Resample documents with replacement independently within each stratum. Use
10,000 PCG64 draws from seed 42. Reuse each draw across readers and scores of
the same panel. Report pointwise percentile limits and an approximate joint
band within each panel at one step. For each nonconstant contrast divide the
absolute bootstrap deviation from its observed mean by the fixed sample
standard deviation of its 10,000 bootstrap means. The 95th percentile of the
maximum across all 15 language or 10 revision contrasts is the panel
multiplier. Center each band at its observed mean and use that multiplier
times its standard deviation. A contrast constant within every stratum has
no empirical resampling dispersion. Display the resulting singleton and
exclude it from the maximum. Use zero if the entire panel is constant.
Use linear quantiles and leave extrapolated bands unclipped.

These intervals describe variation across observed documents. They do not
account for new seeds, repeated inspection, different panels or multiple
training stages. A singleton can arise at a ceiling and does not establish
zero population uncertainty. Never pool endpoints. Some suffixes recur and
the constructed histories change with width.

Recheck each source against its existing development commitment. Require the
same cases in all four readers. Match simple effects and their pointwise
intervals to the previous paired estimates where available, check the main
effects and interaction against the four means for every stratum, and verify
that the wider loss contrast equals the 4K contrast plus the gain contrast.
Only aggregates and commitments leave the private store. This analysis needs
no checkpoint inference or independent evaluation split.
