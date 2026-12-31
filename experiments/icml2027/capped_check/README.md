# Independent numerical check of capped memory

The [registered experiment](../capped_memory/DESIGN.md) compares three background weights at fixed lexical addresses. This verifier reads complete development receipts and their aggregate reports. It uses NumPy and Python's standard library, loads no model or prompt, and writes no data.

Run from `experiments/icml2027`. Supply the same donor, 16K crop and 65K control directories used by the original scorer. Set `CAP` to its new pair directory, `RESULT` to the proposed aggregate JSON and `PIN` to the **independently retained twentieth receipt** from the scoring log.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m unittest discover -s capped_check/tests
python -B -m capped_check --private "$CAP" --summary "$RESULT" --receipt "$PIN" \
  --archive "$DONOR" --short "$CROP" --long "$LONG"
```

A successful check covers all four 21-file receipt chains. It binds the cap's source files, checkpoint, target order and route commitments to the published controls. It compares each deployed native and cue score in both pointer modes against the archived 65K controls on both prefix conditions. The 16K comparison uses the corresponding policy. The 4K comparison always uses the original native crop. These are deployed log losses before any separate probability correction.

The verifier takes one mean over the 512 targets in each reciprocal pair before differencing conditions. It reuses the same 10,000 seed-42 draws for every contrast, directly indexing ten complete pairs with replacement in each language. It checks 68 sets of means, domain estimates, percentile intervals and positive, negative and tied counts. It enumerates all 1,048,576 primary sign allocations in batches. Integer counts and decisions must match exactly. Floating comparisons allow absolute error up to 1e-12.

A positive cap gain means lower loss under the cap. A positive swap means donation raised loss. The gain interaction subtracts original gain from donated gain. The older-background interaction subtracts donated contribution from original contribution. The primary decision requires a positive lower interval bound for cue cap gain. The long-context decision additionally requires positive lower bounds against the matching 16K crop and donated prefix. The separate older-background decision uses recent-only minus capped loss.

The archive stores ordered-page digests, switch totals and numerical diagnostics. Their consistency can be checked without reopening the original examples. Coincident scores can hide redirects, so the checker bounds their count using all 32 targets together. Actual address selection, forward causality and dense-state reconstruction require the original model-side checks. This replay supplies no independent training seeds, benchmark evidence or inference timing.
