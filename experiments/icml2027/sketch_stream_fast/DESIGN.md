# Can a cheaper implementation preserve the two address reads?

[Fast serial path](README.md) · [Original request and audit](../sketch_stream/DESIGN.md) · [Prior measurement](../sketch_stream/README.md)

## Scope and sequence

The original GR results on the familiar 64-document development panel
and generated timing fixtures are known. Register this comparison before
using the optimized path on those documents. Nothing here selects model
weights, addresses, cases, context length or a new prediction rule.
A lower CPU time is useful only when the same retrieval and prediction
work survives. The end-to-end comparison of the original implementation
keeps its own [protocol](../sketch_service/DESIGN.md).

Bind to the same original F2 step 11,778, frozen heads, 16,384 IDs and
4,096 short neural rows per document. At request entry 12,288 IDs are
lexical history only. Use 3,840 short prompt rows and then 256 successive
pre-emission states. Commit each target only after its forecast. Never
supply a long neural state to either path. Verify all saved offline and
serial receipts before reporting.

## Equivalence first

Run retained optimized requests on **all 64** histories. Use the
unchanged [bulk audit](../sketch_stream/audit.py), including independent
addresses, postings, feature values, predictions, clipping and work.
Check each hit, predicted ID, clipping flag and work count against the
original serial record. Compare NLLs with the original serial and offline
records. Enforce a maximum absolute error of 1e-12 on continuous results
for each comparison and report the maxima. Count byte differences in
the returned NLL vector separately. A differing last bit within tolerance
is compatible with numerical equivalence. If any audit fails, stop and
report it. Do not use a successful subset for a speed claim.

## Paired timing

After all checks pass, time fresh requests for **both** implementations
on the first 16 documents in original order, four per domain. Use a
single numerical CPU thread. Warm both implementations on generated
inputs, including both native builds, outside timing. Start with a fresh
index every time. For zero-based document i, run original first when
`(i // 4 + i % 4) % 2 == 0`, optimized first otherwise. This alternates
order twice per domain. Take exactly one measured pair per document.
Include setup, prompt, predictions, acceptance, recording and release.
Charge matching callbacks and return under all three clocks, with the
same 3,861 ordered marks per request. Reconcile each phase sum exactly.

Check each timed result against its own retained result byte for byte
and verify work. Persist completed checked pairs only. Disclose any
interrupted pair and retry the whole incomplete pair without replacing
completed observations. Never discard slow measurements. Publish per-arm
phase sums including zero marks and marginal times without document IDs.

Report total original time divided by total optimized time, per-arm
medians, median within-pair ratios, faster counts and direction by
execution order for process CPU, thread CPU and wall time. Require a
process CPU ratio of at least 1.5 with strictly lower optimized time on
at least 12 of 16 pairs to recommend this code for an integrated test.
This descriptive threshold is a development decision. The neural model,
training, data reads and any GPU transfers remain outside these clocks.
There is no inference about service latency or quality at longer lengths.
