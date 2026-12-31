# The address penalty persists within a single source

Native F2 at update 8,954 scored **0.02045 nats worse at 16K than at 4K**, even on uninterrupted passages from a single source member. The cue rule recovered 0.02283 [0.00347, 0.04822]. After that repair the difference from cropping was too uncertain to establish an advantage. A packed 65K window by itself cannot explain the penalty.

## Population and uncertainty

The [fixed roster](roster.json) includes all 24 eligible source members with at least 16,640 positions in the original long development packet. The last 16,384 tokens of each selected member supply context and the final 256 targets. This yields 6,144 observations in 192 prediction blocks. One ending coincides with a previous long-panel suffix. The 24 members come from 13 parent rows, including 22 Chinese members in 11 rows and two English members in two rows. The English mean has very little precision.

The [analysis](evidence/comparison.json) draws whole parent rows 10,000 times within each language with seed 42 and preserves the original language weights. The three readers score identical suffixes. The following paired differences use 4K loss minus the indicated 16K loss. Positive favors the extra context.

| Reader | Native 16K NLL | Native context gain [95% interval] | Cued context gain [95% interval] |
|---|---:|---:|---:|
| F2, step 8,954 | 5.49818 | −0.02045 [−0.04580, −0.00324] | 0.00238 [−0.00728, 0.01439] |
| F1, step 8,954 | 5.52279 | −0.01565 [−0.04157, 0.00079] | 0.00105 [−0.00696, 0.01243] |
| F2, step 8,834 | 5.57345 | −0.02040 [−0.04531, −0.00324] | 0.00577 [−0.00458, 0.01895] |

At 8,954, F2 had lower native 16K NLL than F1 by 0.02461 [0.00083, 0.04404]. Their difference in extra-context gain was −0.00481 [−0.01149, 0.00368]. F2's gain changed only −0.000055 [−0.00416, 0.00406] over the 120 additional updates on 65K training windows. This snapshot shows no reliable improvement specific to extending the reader's input.

## What changed inside F2?

- Native longer context helped 9 of 24 members and hurt 15. Average gain was about −0.0017 in English and −0.0222 in Chinese. First-slot gain was 0.05036 [−0.08990, 0.20387], followed by −0.02274 [−0.05197, −0.00320] on later slots.
- The full writer forced to read only the 4K addresses recovered 0.02389 [0.00617, 0.04798] against native F2. Its gain over cropping was 0.00343 [−0.00409, 0.01428]. Disabling the pointer on both widths yielded a native 16K gain of 0.00163 [−0.00731, 0.01539].
- The [fixed cued alternative](../cued_gate/DESIGN.md) redirected 79 of 192 blocks. Compared with native F2, 16 members improved, seven worsened and one tied. The average repair was approximately −0.0023 nats in English and 0.0251 in Chinese. Direct forwards agreed with blockwise reconstruction for every target and for both pointer modes.

Within-member history does not guarantee a distant dependency. The selected lengths, two-language imbalance, shared parents and one training trajectory limit inference. This comparison does not demonstrate a useful 65K, 262K or 524K window.

## Reproduction

Use the [registration](DESIGN.md), existing cycle-four and pilot roots, and a separate private directory outside the repository. Run from `experiments/icml2027` with that directory, `../hl-block200` and the repository root on `PYTHONPATH`. The complete 72-record private archive reproduced the aggregate byte for byte. Keep the per-target scores outside Git.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -BS -m member_tail.panel --pilot "$PILOT" > roster.json
cmp roster.json member_tail/roster.json
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider member_tail/tests
args=(--pilot "$PILOT" --root "$ROOT" --private "$PRIVATE")
python -B -m member_tail.run "${args[@]}" > members.json
cmp members.json member_tail/evidence/comparison.json
receipt=$(python -BS -c 'import json; print(json.load(open("members.json"))["receipt"])')
python -B -m member_tail.run "${args[@]}" --replay --receipt "$receipt" > repeated.json
cmp members.json repeated.json
```
