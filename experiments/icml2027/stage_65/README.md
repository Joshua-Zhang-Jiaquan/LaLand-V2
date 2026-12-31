# The 65K stage ended with lower language loss and a remaining long-context penalty

[Paired comparisons and four-reader reference results](TABLES.md) · [Profile-to-end changes](../within_width/README.md) · [65K versus 4K at the same exposure](../window_gain/evidence/windows-10882.json)

**Keep F2 as the primary language candidate and F1 as its control.** At the final step, F2 lowered ordinary 16K loss by 0.01803 nats per target relative to F1. It also scored better on the 40 constructed 65K histories. Within F2 the 4K crop still gave lower loss than using all 65K tokens. The recommendation concerns this development trajectory, with a single seed and no protected test data.

## How much of the extra history helped?

* The [ordinary panel](../retained_context/evidence/step-10882.json) measured 16K and 4K views on identical documents. From step 8,834 to 10,882, F2 improved by 0.20592 nats at 16K and 0.20324 at 4K. The 0.00268 difference [0.00060, 0.00490] is small. Its final context gain was +0.00250 [−0.00599, +0.01278]. The predeclared condition required positive lower limits for both the change and the final gain. F2 missed the final gain criterion. The gain change for F2 minus the gain change for F1 was −0.00061 [−0.00278, +0.00170].
* The [constructed panel](../within_width/evidence/step-10882.json) starts at step 8,954 after the first 120 updates at 65K. Over 1,928 additional updates the penalty for using the full 65K input declined for every reader. F2 reduced the penalty by 0.00822 [0.00235, 0.01543]. The penalty fell on 28 of 40 histories but still averaged 0.02167 [0.01089, 0.03488] at the end.
* H1 kept the latest answer in 35 of 40 revision cases, H2 in 33 and F2 in 25. H1 minus F2 was +25 percentage points [7.5, 42.5]. F2 gained three cases and lost two. The change in the H1 advantage over F2 was +7.5 points [−10, 25]. Retain the hierarchical models as controls for revisions. Neither these outcomes nor perfect intact recall alone demonstrate reliable use of the entire input.
* The [4K reference](../shared_stages/evidence/all-10882.json) used matched text with Qwen3.5-4B. Its absolute gap remains substantial for every reader. Fixed half copying lowered the LaLand losses but worsened the Qwen score, so it would be misleading to attribute all gap reduction to the trainable reader.

## Verification

Run from the experiment directory. The public check reconciles both time points with the ordinary trajectory, four final boundaries, signed loss differences, revision counts, reference gaps, input commitments and earlier F2 report. The private analysis additionally verifies the original reports before reconstructing paired uncertainty. The [within-width executable](../within_width/README.md) and [ordinary trajectory executable](../retained_context/README.md) document those inputs.

~~~sh
python -BS -m stage_65 | cmp - stage_65/TABLES.md
python -BS -W error -m unittest discover -s stage_65/tests
~~~

The panels have different targets, context lengths and units. We did not pool their effect sizes. Reported intervals give conditional sampling uncertainty and omit training-seed variability and corrections for repeated comparisons. The extra history on the constructed panel may cross document boundaries.
