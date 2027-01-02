# Can a reader retain the right page across an interruption?

## Scope and design commitment

Freeze before computing these trajectories. Use the 240 ordinary development
histories already included in [the calibration analysis](../calibrated_cache/README.md).
The 16 shared sources stay excluded. Replay the original aggregate byte for byte
before scoring. The neural distribution is the frozen 4,096-position forecast
from F2 step 11,778 including its trained pointer. No optimization, new neural
inference or new held-out cases enter this study. These histories informed
method design. The outcome is exploratory regardless of the intervals.

A long packed stream gave little evidence for using earlier unrelated text.
Here the question is narrower. An opening already helped before the interruption.
Does its value survive in the presence of many other openings?
This is a constructed memory problem. The neural context stays fixed and there
is no test of a naturally coherent 286,720-token text or its language model.

## Geometry

Each recipient has a 12,288-token original opening, 22 intervening openings of
12,288 tokens each and a 4,096-token ending. Prediction starts at zero-based
position 286,464. The last possible original-opening successor is at 12,287,
a lag of 274,177. The interruption occupies 270,336 tokens. All 256 predictions
use the original neural losses, 3,840 prompt tokens and the same accepted suffix.
No key, extension or successor crosses a segment boundary. Each opening keeps
one independent index. The reader knows segment boundaries and which stream is
recent. It receives no marker for the relevant opening.

Keep the original adjacent reciprocal pairs. Each of English, Chinese, math and QA
has 30 pairs. Seed 20270102 with NumPy PCG64 partitions each domain into two
halves of 15 pairs. For one half, the opposite 30 openings form the donor bank.
Reverse halves for the other direction. Shuffle the eligible bank once, then take
22 consecutive openings cyclically at stride two for each pair in recipient
order. Independently permute these 22. Every opening serves exactly 11 pairs.
Use identical ordered fillers for both recipients and all controls. No self,
partner or ending can be a filler. Fixed assignment SHA-256 follows.

```
f96d7a5bb9794f148a55ecf2a1a351644f98d057925f09edd2154bb752ad4fe8
```

Source authentication comes from the earlier development manifest. Require
distinct whole windows. Count duplicate openings, collisions between roles
and exact runs of 32 tokens shared by each scored suffix and individual
openings. As a sensitivity check report the mean again after dropping any pair
whose suffixes overlap an assigned filler at that length. This check is
post-scoring. It never changes assignments, predictions or primary decisions.
A lexical match need not imply a duplicated source. Different indices need
not imply independent authors or absence of shorter matches.

## Predictive state

For each of the 23 pages, merge its postings with the same visible recent
segment. Keep the four latest successors of the matching four-token key and
the longest matching suffix among them, up to 16. If none match, query the
three shorter keys with the same four-posting cap per key. Use the
[calibrated reader](../calibrated_cache/__init__.py) independently for each
page and for a recent-only specialist. Its two gates use separate posteriors
on copy fractions 0, 1/32, 1/2 and 15/16. All 24 specialists and the outer
state reset once at the beginning of each suffix.

The outer prior places 1/2 on recent and 1/46 on each other specialist.
Before observing accepted token t, the weight of specialist j is proportional
to its prior times its product of probabilities for the **preceding** accepted
tokens. The forecast is the full weighted sum of their normalized laws.
Combine sparse increments without truncation. Evaluate in log space, then
update each specialist and the outer state on the same accepted token.
Every joint permutation of the pages and their states must preserve the
forecast. The method cannot see an assignment index to choose a page.

For every prefix, the posterior's cumulative loss equals the negative log
of the prior-weighted sum of the specialists' likelihood products. Keeping
just one term bounds its excess over recent by log 2 and over any single
page by log 46. Dividing by 256 gives about 0.00271 and 0.01496 nats per
target. These bounds do not guarantee identification of the relevant page. If the
single aligned expert already improves a lot, the bound can explain a
positive average gain without any explicit retrieval classifier. Report the
pre-token weight of the aligned expert and how often it strictly beats all
other pages. Never use these diagnostics to route or tune.

## Matched controls

| Name | Change from the posterior |
|---|---|
| recent | Use the calibrated recent specialist alone |
| removed | Replace the aligned expert with a duplicate of recent and keep its prior |
| exchange | Replace the aligned opening with the partner's opening |
| rotate | Preserve aligned keys, positions and lengths, shift only successor IDs by 6,144 modulo 12,288 |
| pooled | Average 23 page probabilities at each position, then update only a single outer choice between this pool and recent |
| fixed | Freeze the outer prior and let each internal calibration adapt |
| global | Merge the latest four across all openings in chronological order and recent before running a single calibration |
| alone | Use only the aligned opening plus recent, which grants the address directly |
| native | Use the frozen 4K neural forecast without any additional reader |

The interventions have separate likelihood trajectories. Share only
identical specialist computations. Rotation can create unlikely continuations.
The exchange and removal comparisons are therefore necessary. Global's
chronological cap can erase older entries even for informative keys.
The pool comparison controls for maintaining all individual reader states.
A page permutation is only an invariance check. This experiment does not
isolate sparse neural attention, causal reasoning or the value of refinement.

## Estimation and decision

Score NLL in nats. Subtract posterior loss from each comparator's loss, average
over 256 targets and both directions of each pair. In each split condition on
the fixed donor bank. Use 10,000 joint PCG64 draws with seed 42, stratified by
domain at 15 pairs each. Verify the count and direct reductions. Use the 97.5th
percentile of the maximum standardized absolute centered deviation over all nine
contrasts in each split. This allocates 2.5% nominal error per split. Report
pointwise 95% limits descriptively. Both directions reuse histories and are
dependent. Pooled 120-pair estimates are descriptive only.

Require a positive scale, strictly positive simultaneous lower limit and
positive mean after removing up to three strongest positive pairs per
contrast in **both** splits. Apply these criteria cumulatively.

1. Controlled distance requires recent, removed and exchange.
2. A mechanism signal also requires rotate and pooled.
3. Advance to cost reduction only if global passes too.

The fixed, alone and native comparisons are diagnostics. Failure at any stage
leaves the stronger claims open. Even a pass gives no natural-context,
out-of-sample, accuracy, training or speed claim.

## Work accounting

For the primary policy charge 23 opening lookups, a shared recent lookup,
24 calibrated specialists and one outer mixture per target. Each opening
holds 49,152 bytes of tokens plus 12 bytes per distinct key of lengths
1 through 4. Report peak and mean logical opening-index bytes per history,
returned postings, output atoms and prefix errors. At most four binary
searches per opening and 48 token comparisons to extend its exact matches.
This accounting excludes scratch space, recent storage, object overhead,
the model, construction time and independent checks. Page count here is
fixed. Scaling by adding pages increases both compute and memory. No wall-time
or low-cost deployment inference follows from bounded lists alone.
