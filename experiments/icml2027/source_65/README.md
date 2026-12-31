# Continuous 65K histories before and after 1,928 more updates

[Endpoint comparison and domain means](ENDPOINTS.md) · [Registered design](DESIGN.md) · [Reproduction](#verification)

From step 8,954 to 10,882, F2's loss on the full history decreased by 0.15185 nats per target. F1 improved by 0.15180. The difference in improvement was +0.00005 [−0.00965, +0.00972]. The earlier advantage of F2 persisted. At the end of 65K training the loss gap was **0.01528 [0.00664, 0.02428]** in favor of F2.

For the same F2 weights at 10,882, replacing all but the final 4K with a partner's text raised loss by 0.03854 [0.01573, 0.06702]. Yet reading the true full 65K instead of the last 16K gave a gain of −0.00308 [−0.02427, +0.01767]. The corresponding gain from 4K was +0.02196 [−0.00079, +0.05021]. Neither reader clears all three criteria. The change in F2's gain over the 16K crop was −0.00205 [−0.00411, −0.00026]. The change in F1's gain was −0.00292 [−0.00491, −0.00103]. These endpoint differences combine additional exposure and optimizer progress. We lack a separately trained 16K-only counterfactual.

An [independent check](evidence/independent-10882.json) of the 216 endpoint intervals and domain summaries matched to within 2.7 × 10⁻¹⁵. Both full-archive replays of the paired changes agreed. The same 110 histories underlie all these measurements. Keep the results separate from development ranking.

## First checkpoint at step 8,954

F2 assigns higher likelihood to the true history than to a mismatched one. The evidence for an improvement over reading the true final 16K is inconclusive. The [prespecified test](DESIGN.md) for useful extra context did not pass. This is a training-stream diagnostic. The ordinary examples are scheduled from step 10,883 onward. Do not use these texts to choose a recipe, replace a development gate or make a generalization claim.

## What was compared

The [roster](roster.json) and the [input commitments](inputs.json) cover 110 different uninterrupted 65,536-position segments. There are 32 English, 14 Chinese, 32 math and 32 QA segments. Pair neighbors in the frozen ranking within each domain, swap the first 61,440 tokens in both directions and keep all 4,096 trailing tokens. Each condition scores the same final 256 tokens arranged in eight 32-token blocks. No answer was inserted. Individual training records need not be semantic units.

The [measured panel](evidence/step-8954.json) uses CPU BF16, seed 42 and 28,160 scored tokens per condition. Estimates are in nats per token. Brackets show 95% percentile intervals over 10,000 draws of 55 intact pairs stratified by domain. F1 and F2 were separately trained. An F2 advantage over F1 cannot identify the marginal effect of enabling a second read in a fixed model.

| Comparison | F2, two reads | F1, one read |
|---|---:|---:|
| Native 65K loss, lower is better | 3.63456 | 3.64978 |
| 4K minus 65K, primary on F2 | +0.02120 [−0.00168, +0.04999] | +0.01939 [−0.00311, +0.04724] |
| 16K minus 65K | −0.00103 [−0.02181, +0.01953] | −0.00144 [−0.02193, +0.01839] |
| Swapped minus original | +0.03819 [+0.01489, +0.06721] | +0.03831 [+0.01577, +0.06677] |
| Native minus cue-gated 65K | +0.00410 [−0.00004, +0.00831] | +0.00483 [+0.00011, +0.00963] |
| 16K minus cue-gated 65K | +0.00307 [−0.01728, +0.02275] | +0.00338 [−0.01706, +0.02281] |

F1 minus F2 loss at full length was +0.01522 [+0.00552, +0.02527]. F2's additional gain over F1 was +0.00181 [−0.00148, +0.00516] for extending 4K to 65K and +0.00041 [−0.00199, +0.00295] for extending 16K to 65K. Their swap effects differed by −0.00012 [−0.00388, +0.00349]. The language advantage remains separable from a distance advantage.

## What the controls reveal

* The 4K-to-65K mean for F2 is +0.13310 on just seven Chinese pairs. English, math and QA are +0.00780, +0.00052 and +0.00631 respectively. These are small, selected groups.
* Disabling the direct pointer reduces the swap effect to +0.00539. In that intervention, 4K minus 65K is −0.00826 and 16K minus 65K is −0.00336. Disabling an inference pathway can change calibration.
* A full writer with only local addresses still has an F2 swap effect of +0.00644 [+0.00374, +0.00905]. Its state can include older inputs. Forcing addresses alone does not isolate linear state.
* The [frozen cue rule](../cued_65/DESIGN.md) redirects 412 of 880 original blocks and 154 of 880 swapped blocks to local addresses. Its 4K minus 65K estimate is +0.02530 [+0.00336, +0.05332] on F2. Its improvement over native is uncertain.
* In the [literal repetition breakdown](SUPPORT.md), 869 of 880 blocks have no earlier complete 32-token match. The F2 swap effect on these blocks averages +0.03860. Shorter repeats, style and formatting are still available. No semantic retrieval claim follows.

The swap changes the plausibility of the prefix and can introduce a discontinuity. A positive swap penalty alone cannot show a benefit over ignoring the prefix. The [more distant intervention](../source_far/DESIGN.md) holds the final 16K fixed.

## Verification

Run in the experiment directory with the documented private roots and a fresh private output directory. Use the final printed receipt to reproduce the aggregate from the saved arrays. All targets, case-level likelihoods, addresses and identity metadata remain private.

```bash
profile=window_gain/evidence/windows-8954.json
pin=265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98
args=(--root "$ROUND" --pilot "$PILOT" --profile "$profile" --expected "$pin" --step 8954 --private "$PRIVATE")
python -B -m source_65.run "${args[@]}" > measured.json
python -B -m source_65.run "${args[@]}" --replay --receipt "$RECEIPT" > replay.json
cmp measured.json replay.json
cmp measured.json source_65/evidence/step-8954.json
python -B -m source_65.recheck --folder "$PRIVATE" --report measured.json \
    --expected 579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073 > independent.json
cmp independent.json source_65/evidence/independent-8954.json
```

The aggregate replay matched byte for byte. An [independent check](evidence/independent-8954.json) decoded the authenticated arrays, reconstructed the cue branches and redrew pairs directly. It matched all 216 intervals, means and domain summaries to a maximum absolute difference of 1.78 × 10⁻¹⁵. The replay reuses inference outputs and cannot detect a model implementation error.

### Final checkpoint and paired trajectory

Repeat the same measurement and verification at step 10,882 with the corresponding window profile, a separate private folder and its own terminal receipt. The final [window profile](../window_gain/evidence/windows-10882.json) SHA-256 is `882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982`. The final aggregate SHA-256 is `3a8fc155c85a1c7014b1f7b41f6f617746ec3202f525650fe490093dc5f996ee`. With both private folders present, run the following from the experiment directory in Bash.

```bash
python -B -m source_65.trajectory --root "$ROUND" --pilot "$PILOT" \
    --private "$PRIVATE"/source-65-{8954,10882} \
    --profile window_gain/evidence/windows-{8954,10882}.json \
    --report source_65/evidence/step-{8954,10882}.json \
    --expected 579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073 \
        3a8fc155c85a1c7014b1f7b41f6f617746ec3202f525650fe490093dc5f996ee \
    | cmp - source_65/evidence/change-10882.json
python -BS -m source_65.endpoints | cmp - source_65/ENDPOINTS.md
```

The final command uses only the checked public aggregates.
