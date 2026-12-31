# When does a block-local KV cache help a long sparse request?

This is a CPU implementation check on generated text IDs. We observed that later tokens dominated the [reference timings](../read_time_131/README.md). The [short incremental study](../incremental_ar/README.md) used another checkpoint and a different request. Freeze the following comparison before evaluating an incremental session on the trained 131K checkpoint.

## Workload

Use the same authenticated F2 weights at step 11,394, seed 42, on one CPU thread in inference mode and BF16 autocast with the parameter cache disabled. Include building the full 130,816-ID exact suffix index and neural prefill. Score 64 forced predictions from the [generated remote-repeat fixture](../read_time_131/DESIGN.md). Compute the greedy decision before accepting the forced ID. Preserve both clean commits, absolute cursors and cumulative lexical odds. Use a fresh request every time. Do not count loading, model verification or preparing the fixture in latency.

| Order symbol | Path | Neural prompt | Queries | Body per emitted token |
|---|---|---:|---:|---|
| A | Original short | 65,280 | 1 | Recompute 32 positions |
| B | Incremental short | 65,280 | 1 | Append one position |
| C | Original full | 130,816 | 2 | Recompute 32 positions |
| D | Incremental full | 130,816 | 2 | Append one position |

Warm up ABCD once. Collect ABDC, BCAD, CDBA, DACB in that order, retaining every measurement. Record CPU process time and elapsed time to prefill, the first prediction and all 64. Report paired ratios of original to incremental for both prompt lengths, separating the prefill and generation terms. Primary reading is the median C/D process CPU time ratio for the whole request. Include all four ratios, their range, operation counts and the storage of local K/V tensors separately from the unmeasured total peak. Do not translate these into a GPU speedup.

## Correctness

Validate the original forced decision signatures against the earlier pinned report. Require repeatability within each implementation, no future IDs in the index, visible-only candidate agreement, correct query counts and an exact common cursor after both commits. Smaller matrix products may change BF16 results. On untimed matched runs compare the logits, normalized base and final probabilities, greedy decisions, forced loss and pointer support at each slot. Also exercise the identical generated initial draw without injecting the remote cue, following it with 64 fresh IDs from the same generator. Confirm the absence of exact suffix hits by an independent scan. This second fixture checks whether agreement is masked by exact lexical copying. It does not enter the timing.

Keep discrepancies, max absolute differences, top-choice counts and summary losses visible. A mismatch to the pinned reference, a skipped measurement or an incomplete work count invalidates the corresponding timing run. A difference between implementations rules out bit equality. A changed prediction rules out decision parity even on these fixtures. These two short continuations cannot establish language quality, unforced generation equivalence or robust application speed. No training or selection decision depends on the result.
