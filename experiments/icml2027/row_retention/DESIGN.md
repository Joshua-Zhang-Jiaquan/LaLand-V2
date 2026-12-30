# Do the segment savings survive a full streamed row?

The [selective replay experiment](../selective_replay/README.md) retained all layer and CE activations on a first 4K segment at 1B shape. It removed about 16% of counted matrix work. The row can contain many segments. Its archive grows and the earlier state can stay live through later backward calls. Keep the retention policy fixed and project two complete row lengths before interpreting the savings. This is a prospective CPU metadata study, separate from actual training, profiles or qualification.

## Full row design

Use the masked hierarchical and flat causal models in the prior experiment, each with 1,013,403,681 parameters, 36 layers, lexical search, two local state updates and a 64-wide copy head. Keep the group size at 16 and segment length at 4,096. Use one plain row per forward, BF16 autocast, no framework autocast cache and a fixed tile of 256 supervised targets. The row lengths are 16,384 and 65,536. Both fit in one group. Use 2,048 supervised targets per masked segment and 4,096 per causal segment. Keep all earlier K/V, raw IDs, postings and additive state visible through the original interface. No reset at segment boundaries.

Compare four schedules at each shape.

* Native checkpoints, with one BF16 conversion of the FP32 vocabulary slice per projection visit.
* A detached BF16 payload reused across all segments and backward recomputations in this row. Keep separate differentiable edges to the FP32 master on every projection visit.
* Row reuse plus retaining all CE activations within each segment.
* Row reuse plus retaining all CE and all layer activations within each segment.

Use the native numerical operator shapes, including the segmented lexical lookup, lagged postings, gathers, reranking and copied IDs. Reuse the [previous tracer](../selective_replay/meta.py) and [storage rules](../costing/probe.py) without changing the sampling intervals, declaring all substitutions. Permit only the two lexical truth values and the active CE count used in the previous study. Require fake tensors only and no fallback kernels. Record current prefix coverage and segmentation through all forward and backward calls. Include exact index and raw-page sizes as well as the K/V payload. The check is designed to detect loss of history or accidental full-prefix recomputation.

## Accounting and validation

Measure sampled tensor peak, forward peak, forward and backward matrix work, vocabulary casts, supervised projection visits and prefix lengths for every segment. Report changes from cast reuse at the same shape. Separate measured segment savings from the full-row projection. Validate all counts against independent predictions of removed products at fixed tile sizes, allow the original early exits during non-reentrant replay and report any mismatch. Check that all trainable gradients are covered. Compare the fresh one-segment case against the prior released values before extending. Use tiny native tensors to check the segmented route, pre-existing state and gradient coverage. Repeat all successful measurements in fresh processes with matching receipts and keep failures.

No inference about actual allocator headroom, kernel efficiency, communication, final row time, checkpoint restart, training quality or exposure beyond the two studied lengths follows from this test. The 1B pair still depends on 200M evidence and its own hardware and storage gates.
