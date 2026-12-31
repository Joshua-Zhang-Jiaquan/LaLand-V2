# Exact greedy decoding from a shared vocabulary and sparse copy terms

31 December 2026. This qualification uses generated inputs and at most the first three authorized training examples per reader from [the copy calibration sample](../pointer_posterior/DESIGN.md). It does not use development documents to choose a formula. It covers the current aligned copy head and a mathematical control that adds a second sparse set. The second set is an arithmetic test only. No extension of a failed development variant is permitted.

## Goal

Find the exact highest-probability token and its log probability without assembling another vocabulary-sized distribution for each pointer. Keep the same vocabulary projection, addresses, teacher forcing and gate terms. The logits still require a vocabulary reduction. This experiment is separate from the live trainer and cannot establish H100 throughput.

The joint distribution has the form

```text
p(i) = c softmax(z)[i] + sum_j w[j] 1[id[j] == i]
```

Here c and w are nonnegative and their total is one. Every token outside the sparse support scores at most the vocabulary maximizer before correction. Adding the nonnegative sparse terms cannot reduce that maximizer's score. The maximum is therefore among that single token and the distinct corrected IDs. Group identical IDs before deciding, including repetitions across recent and distant pages. Resolve equal scores by the smallest token ID. A vocabulary tie with an addressed ID must not double-count its correction.

## Qualification

Compare greedy ID and log probability with a literal full-vocabulary scatter reference in FP64 and with the checked FP32 implementation. Cover shared and disjoint IDs, matching a vocabulary maximum, all-copy, all-vocabulary, padding, equal scores, invalid inputs and extreme finite scores. Include a large vocabulary. A full-vocabulary reference exists only in the verifier. Require the same IDs and absolute FP64 error below 1e−10 on the generated cases. For the training cases, require identical greedy IDs and maximum absolute log probability error less than 0.00002 nats on FP32. Report any near-tie mismatches and do not authorize deployment after a failure. Under BF16 inference cast vocabulary logits to FP32 before the reduction as in the existing head.

Count retained intermediate elements and any extra vocabulary-wide allocations on the same inputs with dispatch tracing. Test the reduction with split vocabulary panels against the same one-shot logits. Do not report theoretical allocation reductions as measured total device memory or tokens per second. Do not change decoding rules, profile code, scheduler requests or training files.
