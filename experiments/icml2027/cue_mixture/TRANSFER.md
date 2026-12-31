# Fixed versus posterior odds on a changed-link test

The [240-case transfer panel](../relay_transfer/DESIGN.md) shifts records, changes intermediate lengths, swaps the links that determine the correct answer and adds competing continuations. F2 is frozen at step 2,048. For each key the primary score requires two correct four-token predictions, one per swap world. All methods use the same two historical pages. Inactive queries stay in the denominator. The 95% intervals use 32 families and stratified resampling.

[All seven neural variants](evidence/transfer-f2-2048.json) · [Matched mechanical comparison](../relay_literal/evidence/paired-f2-2048.json)

| F2 input or control | Exact /128 | Correct in both worlds /64 | Paired rate and 95% interval |
|---|---:|---:|---:|
| Actual prompt | 0 | 0 | 0% [0, 0] |
| Inferred intermediate | 37 | 12 | 18.75% [12.50, 26.56] |
| Equal soft weights | 18 | 7 | 10.94% [7.81, 15.63] |
| Updated soft weights | 18 | 7 | 10.94% [7.81, 15.63] |
| Literal control | 0 | 0 | 0% [0, 0] |
| Fixed commitment | 30 | 10 | 15.63% [9.38, 21.88] |
| Updated commitment | 30 | 10 | 15.63% [9.38, 21.88] |
| Mechanical continuation | 68 | 28 | 43.75% |

Updating the odds produced zero paired wins and zero losses against fixed weights under each of the two channel definitions. The commitment variant lost two pairs relative to the inferred intermediate alone. Against mechanical continuation it lost 18 and gained none, for a difference of −28.13 percentage points [−35.94, −18.75]. The mechanical control was designed after earlier linked results. It solves a constrained string task. It has no output distribution for general text and can copy a convincing distractor.

Among the 55 main cases with both pages, an active cue and a competing continuation on the first page, commitment returned the target 17 times and the first-page continuation 13 times. The first-page alternative remains a problem. On broken links commitment returned a conflict once in 32 trials. Mechanical continuation returned one nine times. Inactive questions, ambiguous links and failed retrieval all stay visible in the [full report](evidence/transfer-f2-2048.json). The earlier linked result is insufficient to justify a learned multi-hop or feedback claim.

## Numerical correction and replay

The initial run failed confidence parity with 15 ordinary and 21 intermediate discrepancies exceeding the fixed tolerance. The [registered correction](NORMALIZATION.md) applied the same FP32 normalization over the full vocabulary when reporting confidence. The maximum first-token discrepancy fell from 0.00006145 to 0.000000030. Every greedy completion in all 1,680 method-case entries matched the original. Inactive cases share their ordinary output. Posterior odds still use the direct channel log scores. The correction concerns reported confidence and does not imply bitwise-identical neural arithmetic.

Start with the [baseline](../relay_transfer/README.md). Save the first run's private data even if the confidence check fails. Verify the manifest against the final printed receipt in file order. Use distinct private directories. Invoke the corrected runner again with the final receipt and `--replay` and compare reports byte for byte.

```sh
args=(--root "$ROUND_FOUR" --pilot "$PILOT" --expected "$F2_SHA"
      --source "$BASELINE_OUT" --pin "$BASELINE_RECEIPT")
python -B -m cue_mixture.stress "${args[@]}" --private "$FIRST_OUT"
python -B -m cue_mixture.normalized "${args[@]}" --private "$CORRECTED_OUT" \
  --original "$FIRST_OUT" --original-pin "$FIRST_RECEIPT"
```

The original pretty-printed corrected aggregate including its trailing newline hashes to `153a94654b087b78f6283f7c62e9c8784bc4b300a05394f1aa5590fd9bc5cd63`. The checked-in aggregate has compact whitespace. Restore the original bytes using `json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"` before passing its digest into the paired mechanical CLI.
