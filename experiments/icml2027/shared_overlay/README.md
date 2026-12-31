# The same 4K continuation rule on F2 and Qwen3.5-4B

**The gap narrowed by 18.6% on these 16 documents. Qwen kept the lead on all 16.**

[Protocol](DESIGN.md) · [Paired scores](paired-9728.json) · [CSV](overlay-9728.csv) · [Independent verification](../shared_overlay_verify/README.md)

![Language loss and the paired change in the F2 gap](overlay-9728.svg)

## The comparison

The two models receive exactly the same 16 development texts and score 256 final IDs per document. The four domains supply 15,312 UTF-8 target bytes in total. Within each domain the numerator is the total negative log-likelihood in bits and the denominator is the number of target bytes. Average the four rates equally. Positive F2 minus Qwen differences favor Qwen.

F2 uses its trained copy head at update 9,728, after 5,568,717,824 positions. The copy-disabled arm is diagnostic. Qwen3.5-4B retains the original padded vocabulary projection. Each model keeps its own probabilities and receives the same [lookup rule](../suffix_cache/DESIGN.md). At a visible four-ID prefix, examine the most recent four matching occurrences, extend up to sixteen IDs and pool the successors tied for the longest match.

The fixed distribution Q averages the original neural distribution P and the sparse matches. It returns P when there is no entry. Static uses an equal mix of P and Q at every step. Online starts with the same equal weights and reweights them using earlier observed targets. Each document starts fresh. All scores use teacher forcing. No query can inspect the current or a future label.

## What changed

The primary estimate is the change in the F2 minus Qwen gap under the online rule. It is **+0.14694 bits per byte [0.07818, 0.24005]**. The point estimate is 18.6% of the original gap. Each document contributes a positive change when scored separately. The estimates after dropping one document range from +0.11908 to +0.16805. **Qwen3.5-4B still has lower loss on all 16 documents**, under every policy.

| Common rule | F2 | Qwen3.5-4B | F2 with pointer off | F2 minus Qwen [95% interval] | Reduction in gap [95% interval] |
|---|---:|---:|---:|---:|---:|
| Original | 1.35583 | 0.56448 | 1.46462 | +0.79135 [0.67485, 0.95970] | Reference |
| Fixed | 1.20661 | 0.57450 | 1.24562 | +0.63211 [0.53056, 0.75811] | +0.15924 [0.08843, 0.25629] |
| Static | 1.22490 | 0.56430 | 1.27695 | +0.66060 [0.56164, 0.78981] | +0.13076 [0.07110, 0.21116] |
| Online, primary | 1.20760 | 0.56319 | 1.24662 | +0.64441 [0.54075, 0.77542] | +0.14694 [0.07818, 0.24005] |

F2 gains 0.14823 [0.07874, 0.24414] bits per byte from the online rule. Qwen gains 0.00129 [−0.00087, 0.00993]. The paired reduction in the gap measures +0.08047 in English, +0.08443 in Chinese, +0.25269 in math and +0.17017 in QA. These domains have only four documents each. The intervals use 10,000 paired within-domain document resamples at seed 42.

The larger reduction in the gap from the fixed rule is partly a consequence of worse Qwen loss. Compared with the fixed rule, online weighting costs F2 0.00099 [0.00082, 0.00133] bits per byte and improves Qwen by 0.01131 [0.00558, 0.02029]. The support search and the update rule have different roles. F2's learned pointer still contributes 0.03901 [0.02369, 0.07282] bits per byte with the index active.

The index had an entry for 1,416 of 4,096 targets. The winning candidates included the target for 1,124. Those labels are used only for attribution. This short panel measures the effect of causal exact copying on previously used teacher-forced examples. It cannot establish a long-context advantage, tell us whether a second neural query is worth its cost or justify scaling. No model selection or checkpoint promotion depends on the scores.

## Reproduction

The original [shared-text packet](../shared_interruption/README.md) supplies the model, tokenizer, earlier scores and text identities. Use the authenticated private checkpoint and a separate owner-only directory for each model. Keep all per-target loss records private. Capture accepts a receipt for a partial directory. Only use the previously recorded digest for a resume. The combined scorer rechecks the full archives. The independent estimator recomputes all 36 statistics before any aggregate can be emitted.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m historical_reader shared_overlay.capture --model F2 \
  --pilot "$PILOT" --primary "$QWEN" --base "$QWEN_BASE" --archive "$ARCHIVE" \
  --checkpoint "$SAVED_F2" --folder "$WORK/F2"
python -B -m historical_reader shared_overlay.capture --model Qwen \
  --pilot "$PILOT" --primary "$QWEN" --base "$QWEN_BASE" --archive "$ARCHIVE" \
  --folder "$WORK/Qwen"
python -B -m historical_reader shared_overlay.run \
  --pilot "$PILOT" --primary "$QWEN" --base "$QWEN_BASE" --archive "$ARCHIVE" \
  --folder "$WORK" --qwen "$QWEN_RECEIPT" --f2 "$F2_RECEIPT" | cmp - shared_overlay/paired-9728.json
python -BS -m shared_overlay.figure csv "$SCORES_SHA256" | cmp - shared_overlay/overlay-9728.csv
python -BS -m shared_overlay.figure svg "$SCORES_SHA256" | cmp - shared_overlay/overlay-9728.svg
```

For the [published scores](paired-9728.json), `SCORES_SHA256` is `788641dff7071ea8d72aa85ad76437de9ea5bfb0f3c953bc68287b7177a998da`. The same 36 statistics passed an independent calculation. Two local evaluations and a replay on the publication checkout produced identical JSON. The source archive recorded FP32 cross-entropies. Reaggregating the stored individual terms in FP64 changed the previous aggregate by less than 0.00000002 bits per byte for each reader.
