# Does subtraction lose information on a trained model?

Freeze the [earlier diagnostics](../value_check/README.md). Test only the S17 step-512 additive model (seed 42, checkpoint SHA-256 `769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572`). The extreme synthetic examples were known before this study. This is a numerical development check. No change to training, screening, route, precision, generated answers, checkpoint or policy. No labels are needed. Keep public output free of documents, case identifiers, tokens, addresses and raw states.

## Existing controls

Take the first two documents in each of the four ordinary development strata. These are exactly the eight documents selected for [independent observation](../shared_dev/worker.py) before the new check. Require the historical text receipt and match both context and suffix identities. Compare the 4,096 and 16,384 position views of the same documents on single-thread CPU BF16. The views and routes reuse data. No independence assumption or inference to other checkpoints.

1. Run the lexical preparation used for a whole clean sequence, one row at a time, including cold start. Inspect all 1,024 and 4,096 block boundaries at the two lengths respectively. Count empty backgrounds separately and require exactly zero state there.
2. Repeat the actual shared-reader prefix commit and final 256-position bank preparation in two-row batches. Compare lexical and protected routes at the same 64 boundaries per length. Preserve the native prefix cut schedule and the exact K/V banks. Check page selection on the lexical suffix against the packed route and verify that the protected route preserves the first older page. Report any disagreements. Do not pool these repeated queries with the full rows. The accounting covers preparation, without a vocabulary head, answer generation, copy fitting or time estimate.

## Numerical reference

Compare the returned background before normalizing or clamping with an independently built FP64 sum on exactly the same K/V activations. Recompute positive key features and each page's write. Omit recency and selected older pages directly, adding only retained rows. No subtractive reference. For each nonempty query measure maximum relative mass error across features, largest absolute numerator difference divided by its matching reference mass, largest absolute difference of numerator divided by mass, and relative L2 error of the state including mass. Report median, 99th percentile and maximum over queries using linear interpolation. Record maximum absolute value in the K/V archive's value tensor.

Check nonpositive masses, the existing stage-opening alarm, the 1/16 residual-mass alarm and both fixed signed-value alarms separately. Report their union, counts of absolute normalized value errors above 1e−4 and misses by the union of the three proposed alarms. Track nonpositive queries separately from finite ratios. The tolerance is a diagnostic scale. It cannot certify an acceptable error in model probabilities, a training gate or a different precision. Repeat in a fresh process with a byte comparison on the aggregate.
