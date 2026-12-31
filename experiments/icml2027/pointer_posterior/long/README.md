# The 16K mixture benefit did not reproduce on packed 65K text

At step 8,954, equal weights on the two sparse copy predictions improved over the native 65K reader. **It did not pass the prespecified comparison with the fixed cue rule or the 4K crop.** Resetting posterior odds every 32 tokens beat the equal weights slightly on this sample. Keeping them across blocks gave no reliable additional benefit.

[Protocol](DESIGN.md) · [Aggregate](f2-8954.json) · [Earlier 16K comparison](../README.md) · [Definition of the cue](../../cued_gate/DESIGN.md)

These are 40 packed development suffixes, 20 English and 20 Chinese, in 20 reciprocal pairs. Each has eight blocks of 32 causal targets. All interventions retain the final 4,096 positions. A donated history exchanges the first 61,440 positions with the partner. Losses use CPU BF16 model outputs with FP64 normalization of the readout. Positive differences below favor the second approach in each subtraction. Intervals are percentile limits from 10,000 resamples of whole pairs within each language, seed 42.

| Reader | Original NLL | Donated NLL | Donated minus original [95%] |
|---|---:|---:|---:|
| 4K crop | 4.90956 | 4.90956 | 0 by construction |
| Native 65K | 4.93913 | 4.93913 | +0.00000 [−0.00905, +0.00841] |
| Fixed cue | 4.91094 | 4.91417 | +0.00324 [−0.00004, +0.00792] |
| Equal mixture | 4.91202 | 4.91445 | +0.00244 [−0.00089, +0.00573] |
| Block reset | 4.91048 | 4.91285 | +0.00237 [−0.00126, +0.00601] |
| Persistent for 256 tokens | 4.91173 | 4.91469 | +0.00296 [+0.00041, +0.00594] |

| Paired difference | Original [95%] | Donated [95%] |
|---|---:|---:|
| Cue minus equal mixture, primary | −0.00108 [−0.00361, +0.00147] | −0.00028 [−0.00301, +0.00318] |
| Native minus equal mixture | +0.02712 [+0.01537, +0.04046] | +0.02468 [+0.01639, +0.03445] |
| 4K minus equal mixture | −0.00246 [−0.00719, +0.00190] | −0.00490 [−0.01013, −0.00093] |
| Equal mixture minus block reset | +0.00154 [+0.00018, +0.00287] | +0.00161 [+0.00043, +0.00296] |
| Block reset minus persistent | −0.00125 [−0.00330, +0.00046] | −0.00184 [−0.00408, −0.00020] |

The primary difference favored the mixture in six pairs and the cue in 14. A two-sided sign-flip check gave 456,894 extreme assignments out of 1,048,576. Replacing distant history changed this difference by +0.00080 [−0.00296, +0.00523]. Within-block adjustment gave a similar small gain even after swapping prefixes. The reset's gain over the cue was +0.00046 [−0.00134, +0.00248] on original text. Its gain over the native 4K crop was −0.00092 [−0.00562, +0.00326].

The [16K result](../README.md) used another checkpoint, different documents and four domains. These two studies alone cannot identify an effect of context length. The 65K panel has been used for earlier decisions. This is exploratory development evidence with multiple comparisons. A swap cost by itself is insufficient evidence of useful long-range modeling.

## Execution checks

An initial attempt stopped during setup before scoring the first pair. We corrected the protocol path and required identity of both ordered address pairs and the redirect mask. The completed run used a fresh private store. All original controls matched existing per-token records. Eight audited sequences gave maximum sparse versus dense discrepancy below 4 × 10⁻¹⁵ nats over 256 checked positions. The sparse reference and deployed scores can differ slightly under normalization. All reported contrasts use the same normalization. Rebuilding the aggregate from the authenticated records reproduced the JSON byte for byte.

The original histories redirected 161 of 320 blocks. The second pointer can require up to 322 additional page reads at 16 addresses per page. The Python implementation evaluates an extra pointer over all eight blocks of each affected input, 312 blocks before optimization. The donated values are 146, 292 and 280 respectively. These are logical counts. Hardware latency and memory remain unmeasured.

Run from `experiments/icml2027` with the private development archive and the historical training source available. The last receipt commits to the ordered records. No individual output is published.

```bash
set -euo pipefail
args=(--root "$ROUND" --pilot "$PILOT" --archive "$DONOR_F2" --private "$PRIVATE")
python -B -m pointer_posterior.long.run "${args[@]}" > measured.json
receipt=d2814e1451626fc710648adb99957679ad8684a741e6320a4545a0cf62b46f16
python -B -m pointer_posterior.long.run "${args[@]}" --receipt "$receipt" --replay | cmp - measured.json
cmp measured.json pointer_posterior/long/f2-8954.json
```
