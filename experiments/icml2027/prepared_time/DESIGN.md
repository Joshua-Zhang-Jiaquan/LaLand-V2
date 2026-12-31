# Can weight reuse make one-slot decoding useful at 131K?

The [step 8,954 comparison](../cast_control/README.md) found repeated casts of the sliced vocabulary table even with native autocast caching. The [131K incremental comparison](../incremental_time/DESIGN.md) disables autocast caching in both treatments. It exposed the actual BF16 scratch shape during warmup. It does not compare either path with the built-in parameter cache. This follow-up separates the decoder and weight choices on the same full-context request before timing prepared models.

## Conditions

Fix the F2 checkpoint at step 11,394, one CPU thread, batch 1, PyTorch inference mode, two queries per prepared block and the original full history in both the neural and lexical reader. Use the [generated repeat fixture](../read_time_131/DESIGN.md) with 130,816 visible IDs and 64 forced decisions. Keep the teacher-forced order, greedy calculation, prefix-only lookup, odds, decoder, voting and both clean commits unchanged.

| Symbol | Weights per request | Body per decision |
|---|---|---|
| A | Original FP32 with native BF16 autocast cache enabled | Recompute 32 positions |
| B | Original FP32 with native BF16 autocast cache enabled | Append one position |
| C | Fresh prepared mixed-precision replica, BF16 autocast cache disabled | Recompute 32 positions |
| D | Fresh prepared mixed-precision replica, BF16 autocast cache disabled | Append one position |

A fresh precision context starts after the first timestamp and ends before the last. Include per-request setup, any replica conversion, prefill and index construction, the first decision, the remaining 63, and synchronous release of the precision and reader contexts. Drop session references inside this boundary. Exclude checkpoint loading, fixture construction, garbage collection between trials and the post-run verification. Capture process CPU and elapsed nanoseconds. Keep one warmup per path and four counterbalanced orders, ABDC, BCAD, CDBA, DACB. Use a fresh context, reader and index on each request. Use the same checkpoint instance for all trials. Do not pool a failed or interrupted trial with another process.

The primary summary is the median across the four within-order ratios of A/D total CPU time. Give each observed ratio and range. Compare A/B and C/D for the decoder, A/C and B/D for preparation, and A/D for the combined change. Report the same summaries separately for prefill including setup, through first decision, the 64 decisions, and total with release. Include absolute median durations and wall-clock ratios, even on a slowdown. Report replica and scratch storage as tensor payloads. No peak, deployment or accelerator extrapolation follows from them.

## Correctness and disclosures

Recheck both reference signatures from the completed incremental study. Require all trials including warmups to match the full positional and decision record for their own decoder. Require the native and prepared weights to give identical decisions and mean posterior loss for each decoder. In separate untimed runs count actual conversions and body work. Compare every emitted logit, pointer term, lexical posting list and accepted step for A/C and B/D on the original fixture and the [no-hit control](../incremental_time/audit.py). Use independent enumeration of visible postings. Require an exact match within each pair and no remaining stale sessions or hooks. Do not infer equivalence between the two decoder shapes.

Use no training or development text, no sealed examples, no additional H100s and no changes to training. The results describe this one request on a shared CPU host. They are ineligible for model selection or claims about unforced long-context accuracy.
