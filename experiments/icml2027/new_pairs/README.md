# What can a page add beyond a strong copier?

[Design](DESIGN.md) · [Causal state](state.py) · [Independent checks](oracle.py) · [Paired analysis](report.py)

The earlier [interruption study](../interrupted/README.md) left two questions.
A global index that remembers just the four most recent matches can lose
a longer continuation. Further, a word receiving credit from the page
might simply continue a familiar phrase. Keep all matches in the new
baseline and give additional probability only to words forming an unseen
bigram. Both indexes are built before a suffix begins. The only changing
state of the primary path consists of three four-value log weight vectors
and 24 page mixture weights including the baseline. Its 36 FP64 values
would occupy 288 bytes in an array. The reference uses Python objects.

This is a development comparison on the existing constructed interruptions.
It uses the original 4K neural forecasts throughout. The earlier distance
decision stands. Later targets and retrospective overlap classes never enter
the predictor. The bigram restriction applies to extra probability over
the copy baseline. Neither the baseline nor the crop has this restriction.

## Result on the original 240 development histories

[Paired tables](TABLES.md) · [Aggregate](result.json)

**Leave the additional page state off.** Both complete replays
returned identical aggregates. The state raised loss to 3.273377
from 3.271838 nats with exact successor pooling alone. It helped
13 of 120 reciprocal pairs and hurt 107. The joint intervals for
base minus state loss were [−0.002837, −0.000317] and
[−0.002831, −0.000170] in the two splits.

| Subset | Positions | Contribution to base minus state loss |
|---|---:|---:|
| Bigrams already observed in earlier pages | 39,236 | −0.002953 |
| All others | 22,204 | +0.001414 |
| Total | 61,440 | −0.001539 |

Every contribution uses the full 61,440 targets as denominator.
The state gave no extra credit on the 39,236 repeated bigrams.
It could add an atom for the observed ID on only 2,565 targets.
Although it blocks direct credit on familiar bigrams, its
normalization still takes probability away from them.

Pooling every matching successor saved 0.052354 nats relative
to recent memory. Its simultaneous lower limit was −0.003285
in split 0. The corresponding limits against removal and exchange
were −0.000544 and −0.000475. **The copy distance criterion also
failed.** The stronger average does not establish a reliable
distance effect across the two donor assignments.

The primary bank peaked at 2,694,772 typed bytes. Searches returned
8.385 four-token matches per prediction on average and 1,047 at
most. All 184,320 forecast positions across the three bank variants
passed direct checks. Maximum likelihood and prefix check errors
were below 3 × 10⁻¹². The state lost at most 0.692851 cumulative
nats to the base forecast on any inspected prefix.

## What has to be stored and read?

* [Pooled successors](pooled.py) retain words and sorted posting addresses.
  The 23-page bank uses 2,260,624 bytes. Two binary searches locate a
  four-token key. The reader can scan as many as 282,532 matches while
  extending to eight and sixteen tokens. It can use temporary counts
  as large as the matched token vocabulary.
* [Exclusive types](unique.py) use 248,070 owner bytes and 46 size bytes.
  Each distinct within-page bigram with an exclusive successor adds
  eight bytes, for at most 2,508,924 bytes in this index. A forecast
  uses 24 boundary searches. Evaluating one supplied ID reads its owner
  and needs at most one further search.
* Together the typed payload is at most **4,769,548 bytes**. The bound
  excludes model and recent memory, sorting and query scratch, Python
  objects, verification arrays and control banks. Generation would also
  need a way to enumerate or sample eligible IDs. This study measures
  the probability of a supplied word.

## Reproduction

Use the [development environment](../interrupted/README.md#reproduction)
from `experiments/icml2027`. Generated tests and the aggregate reader
require no private inputs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider new_pairs/tests
```

The private replay accepts the named arguments of
[`interrupted.run`](../interrupted/run.py), without its positional scope.
This entry point only replays the original ordinary development panel.
It verifies the crop, full and swapped histories against the authenticated
calibrated result before forming the 23-page banks. A separate exhaustive
scan checks all matched successors, blocked counts and observed owners on
each of three interventions. Likelihood identities cover every prefix.
The removal control is shared by the two members of each reciprocal pair.
Each member gets an independently initialized state. The three indexes
never share an adaptive update.

Run `new_pairs.run` twice under the historical source checks. Compare
the outputs byte for byte. On agreement, call `new_pairs.validate` on
the decoded aggregate and pass it to `new_pairs.report.render`.
Publish no input words, lookup tables or history-level losses.
