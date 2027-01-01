# What changed at a fixed training width?

## Final eight updates at 524K

The [last 67,108,864 positions](evidence/step-11778.json) changed F2’s gain from the full window by +0.00035 nats per target [−0.00117, +0.00180]. F1 changed by −0.00003. The difference of +0.00038 [−0.00163, +0.00235] is unresolved. H2’s change relative to H1 was −0.00094 [−0.00470, +0.00265].

All four readers ended at 40 of 40 original facts and zero reproductions after removal. F1 started with 39. F2, H1 and H2 each finished with one fewer correct revision than eight updates earlier. The [distance check](../literal_control/TABLES.md) explains why revisions measure how a local correction competes with a distant fact.

## Final 136 updates at 262K

The [matched comparison](evidence/step-11650.json) spans 570,425,344 more positions. At full width each reader still lost to its 4K crop. F2's penalty fell by 0.00164 nats per target [−0.00062, +0.00386]. F1's fell by 0.00178. The difference in those improvements was −0.00015 [−0.00329, +0.00303]. H2's penalty fell by 0.00319 [+0.00034, +0.00623]. The difference from H1 was −0.00117 [−0.00560, +0.00349]. These paired intervals are exploratory.

On edited facts, F2 lost five correct revisions and gained none. H2 gained one and lost two, finishing with 35 correct answers out of 40. Every reader retained all 40 original facts, and none reproduced them after removal. The [fixed 131K check](../fixed_131/FINAL.md) keeps the length of the input constant across three training stages.

[Observed changes and transitions at 65K](evidence/step-10882.json) · [Interpretation](../stage_65/README.md)

Compare each reader after its initial 120 updates with the same reader at
stage end. The cap, target suffixes and evaluation examples stay fixed.
Each stage comparison stands alone.

| Width | Profile | End | Further updates |
| --- | --- | --- | --- |
| 65,536 | 8,954 | 10,882 | 1,928 |
| 131,072 | 11,002 | 11,394 | 392 |
| 262,144 | 11,514 | 11,650 | 136 |
| 524,288 | 11,770 | 11,778 | 8 |

## What did the last 392 updates at 131K change?

The [paired observations](evidence/step-11394.json) follow 822,083,584 more training positions after the initial profile. On 40 constructed histories, F2's gain from 4K to 131K rose by 0.00038 nats per target [−0.00381, 0.00465]. Exactly 20 histories improved and 20 regressed. F1's change was +0.00058. The paired difference was −0.00019 [−0.00309, 0.00286].

F2 switched to the latest value on three revisions and lost it on one. H1 gained five and lost one. Both H2 and F1 had fewer changes. See the [earlier starting point](../fixed_131/README.md) for the comparison over all 512 updates.

## Reproduction

Run from the experiment directory with the same NumPy environment used for
the window reports. The command writes only an aggregate JSON record to stdout.

~~~sh
python -B -m within_width --root "$ROUND_FOUR" --step 10882
~~~

The release must include all four verified boundary receipts and the public
window report at both steps. The reader checks each development file against
its published SHA-256 before parsing. It replays the original window analysis,
including the ordinary 16K controls, and requires matching panel identities,
control counts and estimates. Floating-point summaries allow a tolerance of
1e-12 for reduction order. The only run inputs are eight development reports.
No model, training log, private example or case prediction is exported.

## Reading the results

The constructed panel compares 4K and full-window NLL on the final 256 tokens
of each of 40 histories. Gain equals 4K loss minus full loss in nats per token.
A gain increase can come from worse 4K predictions. Inspect both losses too.

Revision uses a separate injected task. Rows of the transition matrix give
the profile reply and columns give the final reply, each ordered latest,
stale, other. A stale reply can become another wrong answer. Latest and stale
therefore have separate rates and changes. Exact controls count matches on
the original task, after evidence removal and with an unrelated query.
Net subtracts removed matches from original matches. A gained match after
removal is a control outcome. The minimum gap describes the original binding.
The revision itself places newer evidence near the query.

Raw reader levels are losses, gains or fractions. Positive changes mean lower
loss, higher gain, higher latest accuracy or lower stale rate. Reader contrasts
use the same direction so positive favors the left reader. Their change is
the final paired advantage minus its profile value. The improved, regressed
and tied counts describe these signed document changes, overall and by language.

We resample 20 English and 20 Chinese documents with replacement within each
language in each of 10,000 draws using PCG64 seeded with 42. A sampled row
keeps both times, both crops and all four readers together. The 95% percentile
intervals apply to equally weighted means of paired observations. Reused
development examples, shared text, multiple comparisons and one training seed
limit inference. These exploratory comparisons do not isolate a mechanism,
measure new natural documents or change the advancement rules.

Run the generated tests in one CPU thread.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -W error -m unittest discover -s within_width/tests -v
~~~
