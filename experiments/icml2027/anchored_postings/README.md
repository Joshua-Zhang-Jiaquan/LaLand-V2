# More two-page hits did not improve paired answers

The [anchored policy](DESIGN.md) spends the same 16 second-query posting slots. When the suffix has a unique match on the first page, it prioritizes adjacent pairs immediately after that match. The [coverage check](evidence/coverage.json) found no ordered pair changes on the 49,152 training questions, 512 linked development questions or 1,888 ordinary blocks relative to the adaptive unigram policy. It improved synthetic coverage enough to meet the preregistered criterion for a neural replay.

| Synthetic main outcome | [Earlier policy](../relay_transfer/evidence/f2-2048.json) | [Anchored](evidence/f2-2048.json) |
|---|---:|---:|
| Both pages on a query /128 | 68 | 85 |
| Both pages in both worlds /64 | 28 | 37 |
| Exact with inferred cue /128 | 37 | 40 |
| Exact in both worlds /64 | 12 | 11 |
| Exact on all four prompts /32 | 2 | 1 |

The paired change in the primary success rate was −1.56 percentage points, with a 95% stratified family bootstrap interval of [−4.69, 0.00]. One pair regressed and none improved. Both policies failed to supply both pages on all eight late-crowd cases. Retain this as a diagnostic allocation. More available evidence alone did not justify changing the default.

The retest used the identical F2 weights, precision and 240 prefixes. It rescored every changed case (23) plus 14 deterministic audits of unchanged cases. It reused the verified earlier predictions on the rest. The 605,024 fresh prefix positions are 37 independent 16,352-position prefills. No training or second writer was introduced.

## Replay

Follow [the original run](../relay_transfer/README.md). Pass the private earlier directory and its final receipt. Use a new empty output directory. After completion repeat with `--replay --receipt "$NEW_RECEIPT"`.

```sh
python -B -m anchored_postings.retest --pilot "$PILOT" --root "$ROUND_FOUR" \
  --source "$OUT" --pin "$FINAL_RECEIPT" --expected "$F2_SHA" --private "$NEW_OUT"
```
