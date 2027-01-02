# Can joint training match the frozen contextual reader?

## Status

This is an independent exploratory comparison on familiar development documents. The aggregate losses, accuracy and reader ordering at step 2,048 and the frozen reference means were already known when this analysis was written. The paired differences, per-domain changes, intervals and endpoint had not been evaluated together. These comparisons do not guide schedules, stopping or checkpoint selection.

## Inputs and scope

Use every one of the 64 ordinary development histories selected in [the original F2 comparison](../context_trial/DESIGN.md), in the same order with the identical final 256 targets and trained pointer. Verify the 16K history bytes and accepted suffix bytes directly. Verify source and candidate manifest, parent, seed and step. Inspect the evaluation code to establish both forecast on the same labels. Do not mix a later checkpoint, fresh cut, 4K inputs or command-task metrics with this comparison. If the alignment checks fail, withhold the comparison.

Use two fixed cuts of the [four trained readers](../matched_screen/README.md).

- Step 2,048. Include every arm even when its previous checkpoint was better.
- The final common step, provisionally 25,344. If the time limit forces one or more earlier releases, use the latest available common multiple of 256 below it and document the actual reason and step. The most favorable checkpoint on the panel is ineligible. Do not count the same cut twice.

For each cut use the final prediction after the second external correction, irrespective of each reader's selected checkpoint. Reproduce the eight reported initial model and corrected-output statistics before reducing. For each history generate frozen reference means from the contextual reader, its separately fitted alternative and calibrated copy, all at the original F2 step 11,778. Require exact reproduction of the archived comparison before extending it.

## Estimates

Make a separate family of the twelve loss comparisons at each cut. Report reference minus trained, in nats per accepted target. For accuracy report trained minus reference in percentage points in a second family of twelve. Use the same domain-stratified paired document draws and simultaneous intervals as [the width study](../width_trial/DESIGN.md). Give the smaller pointwise intervals, all estimates and the four domain effects. Include ties. A better mean alone cannot decide a close comparison. Do not infer the number of individual corrections or regressions from paired rates.

The two systems share the source histories. The joint screens additionally train F2, the pointer and the external heads on repeated ordinary packets. The frozen readers use a separate optimizer, support and training data allocation. GPU and CPU implementations and tie handling can differ. Describe any step-zero native discrepancy and normalization tolerance. The contrast measures two end-to-end systems on a reused panel, with no cross-seed or multiple-look guarantees. A difference does not isolate a single mechanism, demonstrate distant evidence use, settle deployment cost or authorize scaling.
