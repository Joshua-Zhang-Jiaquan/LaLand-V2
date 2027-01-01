# Do features from two retrieved pages improve next-token likelihood?

The earlier [raw access calibration](../pair_access/TABLES.md) ranked the
right ID first in every four-record case with aligned pair features. Yet its
NLL was 3.059617 nats per answer, versus 0.733556 with additive weights shared
over offsets. This follow-up fixes a new fit and new generated cases before
observing them. It measures full-vocabulary probabilities on a small synthetic
task. It never updates a neural model or uses a training or benchmark corpus.

## One pass on identical examples

Use the same 192 generated training quartets of 640 visible IDs, in the same
order as the [original student comparison](../equality_probe/DESIGN.md).
Four fresh softmax heads each make 192 updates and see all 768 examples once.
All use FP64, zero initial weights, an independent trainable intercept for
each of 96 IDs, learning rate 4 and ordinary SGD on mean 96-way cross entropy
within each quartet. Apply each gradient simultaneously. No momentum, weight
decay, temperature, tuning or model selection. Report only the final fit.
A gradient at a fixed zero head on every example would be a different update.

Get the same pair of historical pages for every treatment with the original
lexical selector. Verify each ordered selection by a separate chronological
scan. Keep all misses. Use only the selected raw IDs and explicit page
availability. Read no label, preferred offset, ID category, template, other
row or noise in any prediction. No answer token occurs in the input.
Use the original causal, permutation, singleton and disabled-selector checks
on the first training quartet, the first new quartet at each length and all
four questions of the first layout of every four-record panel.

## Features and work

Each visit contributes a one-hot coordinate, divided by the square root of
the number of possible visits for that head. Repeated coordinates add.
Use unordered token pairs. No coordinate includes an offset or is assigned
a special weight based on its token values. A missing page omits its terms
without changing the divisor. A missing pair contributes no pair features.

| Head | Visits on two complete pages |
|---|---|
| Additive | Each token of either page, 32 |
| Aligned | One pair at each corresponding slot, 16 |
| Shifted | Pair each slot with the next slot of the second selected page, wrapping once, 16 |
| Cross | Every combination of slots across the two pages, 256 |

Report visits and distinct active coordinates before looking up weights,
including coordinates without fitted weights. Also report learned coordinate
counts. Aggregate identical coordinates within each example before the
96-way dot product. Same optimizer and exposure do not equalize capacity,
operation count or cost. No accelerator or wall time claim follows.

## Frozen evaluation

Reuse the 24 [two-record quartets](../equality_probe/DESIGN.md) at 640 and
1,280 and the 12 [four-record layouts](../equality_probe/BINDING.md) at 1,280.
These reused development backgrounds are exploratory. Generate 12 additional
layouts from independent streams under the seed namespace
`pair-probability-v1/42/{i}`, for zero-based i. Repeat all four assignments
and four questions per layout. Draw four unique eight-ID keys without
replacement from 48 through 79 on a random background of IDs 0 through 47.
Place their pages at 0, 18, 36 and 54, adding one to a nonempty random subset,
then randomly permute ownership. These ages exceed the local window.
Keep each archive fixed across four questions and keep the query fixed across
four assignments. Evaluate five matched versions, with no refitting.

* Fresh uses value IDs 80 and 81 in the final slot of each page.
* Common swaps slot 15 with the same random slot from 8 through 14 in all
  four pages. This preserves aligned pair counts.
* Split swaps slot 15 with a separate slot in each page, randomly assigning
  8, 10, 12 and 14 without replacement. This preserves token bags and prevents
  alignment even under a one-slot shift.
* Unseen recodes the two values as 82 and 83 at slot 15. Both IDs are legal
  and absent from fitting. The answer rule stays fixed.
* Distractors keeps the final values and overwrites two distinct random
  filler slots from 8 through 14 on each page with 80 and 81 in random order.
  The two filler values are constant across assignments of a layout.

Check each constructed archive, query, legal vocabulary and address age.
Require unchanged selections across fresh, common and split, and exact
equality of logits for the corresponding feature-preserving permutations.
All views of a layout remain dependent. The generator uses template positions
only to construct and audit examples.

## Estimand

The primary comparison is additive minus aligned mean NLL per answer on the
original 12 competing-record layouts. A positive value favors aligned access.
Report the shift control and cross-page alternative on every panel.
Compare aligned and cross with additive, and aligned with shifted. For each
give the paired mean gain and signs over whole layouts or quartets, with
absolute gains up to 1e-12 counted as ties. Also report mean NLL, geometric
mean probability of the observed ID, greedy accuracy over all 96 IDs, strict
binary signs, ties within 1e-12 and complete greedy groups. Greedy ties choose
the lowest ID. Use the original vocabulary scorer without thresholding.
No checkpoint or panel can replace the primary comparison.

A correctly ranked token can still have low probability. Additive features
can concentrate mass on the two frequent labels without predicting their
relation. Success on observed value pairs can be table memorization.
This diagnostic does not establish unseen-value reasoning, natural-language
performance, efficiency, a benefit of a neural loop or a scaling decision.
