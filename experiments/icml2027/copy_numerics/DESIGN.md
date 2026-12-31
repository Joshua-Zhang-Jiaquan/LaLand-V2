# Disagreement between normalized pointer scoring and the dense evaluation path

On 31 December 2026 the [late checkpoint fit](../copy_late/DESIGN.md) stopped at the 104th fitting document. The first 103 private statistics are preserved. The original `0.0002` per-target threshold remains in force. The test did not reach a fit, second packet or late development comparison. Do not treat a diagnostic implementation as a successful replication.

## Scope

Authenticate the saved receipt chain and confirm this failure on the first rejected document. Compare the first and last successful documents as controls. These three are all in the original training packet. Use the exact frozen CPU BF16 model and 32-position tiles, with one CPU thread. Preserve the original gate and report both the pass and fail controls. No change of logits, reader, coefficients, vocabulary or data. Do not record case predictions or access development examples.

## Decomposition

Let R be the original reference NLL computed in FP64 from the vocabulary logits and normalized pointer. Compute successive target losses with the following changes.

1. Replace the vocabulary component with the FP32 log-softmax used in the installed head.
2. Read the target directly from the head's assembled log scores. This accounts for mixture arithmetic and repeated-address pooling.
3. Normalize those same scores in FP64.
4. Apply the original FP32 log-softmax to the assembled log scores.

Report each signed increment at the largest absolute mismatch and the maximum absolute, mean absolute and exceedance count for each increment and total across all 256 targets. Check that the increments sum to the original difference for every target. Treat these as computational effects conditional on an order of substitution. Compare the installed target-only loss with the same vocabulary scores. Also evaluate FP32 explicit log-sum-exp of the assembled scores and FP32 chunked reduction with 1,024 classes per chunk. These are numerical diagnostics. They cannot authorize replacing a published gate. Maintain an independent small fixture for duplicate, missing and rare targets.
