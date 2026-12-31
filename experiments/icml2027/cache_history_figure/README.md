# Older lexical cache history on continuous training records

![Paired effects of cache length, swapping older entries and updating weights under two fixed neural baselines](history.svg)

[Full precision CSV](history.csv) · [Protocol](../suffix_history/DESIGN.md) · [Aggregate](../suffix_history/f2-f1-8954.json)

**Primary result.** At step 8,954, extending the lexical cache from 16,384 to 65,536 tokens reduced F2 loss by 0.06138 nats per target [0.01344, 0.12342] with native 16K neural predictions fixed. The 65K posterior gained 0.35473 [0.25914, 0.45498] over that neural base. Exchanging only the oldest 49,152 cache positions between same-domain partners increased loss by 0.06305 [0.01498, 0.12511]. The final 16,384 tokens and every neural prediction stayed unchanged. Panel B repeats the interventions with the cued 65K neural predictions fixed.

**Population.** These 110 uninterrupted records were scheduled for training from step 10,883 onward. Each record contributes the same 256 final targets under all conditions. Intervals resample 55 reciprocal pairs within domain 10,000 times at seed 42, weighting each domain by its number of pairs. The primary gain was positive for 36 pairs, negative for 18 and tied for one. Domain means vary considerably, with only seven Chinese pairs and 16 each in English, math and QA. This reused training cohort remains separate from the earlier inconclusive [packed development result](../cache_figure/README.md). It cannot support model selection or held-out performance claims.

**Interpretation.** On a suffix match, fixed Q averages the neural distribution with counts of previously observed successors. The posterior updates the weight assigned to Q and the neural base using earlier targets. The 65K cache offered the correct token from outside the 16K crop for 1,397 targets, including 1,394 with a matching successor strictly more than 16,384 positions back. These counts measure available copying opportunities. They do not indicate how often the model would generate those tokens.

On the primary condition the posterior's length gain exceeded fixed Q's by +0.00216 [+0.00069, +0.00387]. The direct 65K advantage of the posterior over fixed Q was +0.00281 [−0.00010, +0.00612]. The protocol requires positive lower bounds on both comparisons to credit the sequential update. The benefit of older cache history alone meets its criterion.

## Reproduce

Run from `experiments/icml2027` with Python 3.10 or newer. The standard-library renderer verifies the aggregate digest, estimates, paired identities, domain weights and decisions. The confidence limits come from the paired report. Each CSV estimate equals reference loss minus alternative loss.

```sh
python -BS -m cache_history_figure.render
python -BS -m unittest cache_history_figure.test_figure
python -BS -m cache_history_figure.render --render
```
