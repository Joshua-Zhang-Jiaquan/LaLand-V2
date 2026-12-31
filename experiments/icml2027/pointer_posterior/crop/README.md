# More distant context still incurs a cost on the matched suffixes

**The native F2 reader lost 0.02100 nats per target when the input grew from 16K to 65K.** The fixed cue reduced this cost to 0.00284 with an interval spanning zero. No reader showed a positive lower bound for its own 16K-to-65K benefit.

[Protocol](DESIGN.md) · [Aggregate](f2-8954.json) · [65K interventions](../long/README.md)

Use the same F2 checkpoint at update 8,954, the same 40 packed development rows and the same final 256 predictions. The 16K crop removes exactly the first 49,152 tokens and restarts the writer. The 65K reader uses the complete row. English and Chinese each contribute ten intact pairs. Each interval resamples the two sets of pairs separately 10,000 times, seed 42. NLL is in nats per token. A positive 16K minus 65K difference favors the wider context. The native 4K crop scored 4.90956.

| Reader | 16K NLL | 65K NLL | 16K minus 65K [95%] | Change in length gain relative to native [95%] |
|---|---:|---:|---:|---:|
| Native | 4.91813 | 4.93913 | −0.02100 [−0.03186, −0.01166] | Reference |
| Fixed cue | 4.90809 | 4.91094 | −0.00284 [−0.00835, +0.00077] | +0.01816 [+0.00838, +0.02982] |
| Equal mixture, primary | 4.90801 | 4.91202 | −0.00401 [−0.00934, +0.00002] | +0.01699 [+0.00793, +0.02765] |
| Block reset | 4.90736 | 4.91048 | −0.00312 [−0.00874, +0.00104] | +0.01788 [+0.00814, +0.02940] |
| Persistent for 256 tokens | 4.90844 | 4.91173 | −0.00328 [−0.00837, +0.00020] | +0.01772 [+0.00832, +0.02910] |

The primary length difference favored 65K in six of 20 pairs. English averaged −0.00717 and Chinese −0.00085. The two-sided sign-flip sensitivity was 90,710 of 1,048,576 assignments. Fewer harmful long-range choices explain a possible advantage relative to native. These results provide insufficient evidence that the added history improves prediction.

At 16K, equal mixing improved over the cue by +0.00009 [−0.00170, +0.00215] on this sample. The corresponding value at 65K was −0.00108. Their paired difference was −0.00117 [−0.00305, +0.00080]. The earlier +0.01072 on [236 other documents](../README.md) came from a different checkpoint and panel. The difference between the two studies cannot be assigned to width. The reset's advantage over equal mixing was slightly larger at 65K by +0.00089 [+0.00001, +0.00200]. This secondary result on reused packed text cannot establish a benefit from preserving state across blocks.

## Reproduction

All 40 short native scores agreed with a separate call to the original reader. The fixed cue redirected 106 of 320 blocks at 16K and 161 of 320 at 65K. The first pair per language supplied 128 dense reference positions. Maximum discrepancy was below 2 × 10⁻¹⁵ nats. The 65K inputs, controls, normalized observations and ordered page decisions were authenticated against their earlier receipts. Full aggregate replay reproduced byte for byte. A [separate calculation](audit.py) normalized two positive weights after each token and directly sampled pairs. All 42 estimates, their domain means and their percentile intervals agreed within 10⁻¹².

The CPU run resumed from 17 complete pairs after a local process interruption. The ordered receipt matched all records before continuation. No pair was replaced. Run from `experiments/icml2027` with the frozen training-side reader and private inputs available. The matched posterior scores use FP64 normalization on CPU BF16 model outputs.

```bash
set -euo pipefail
args=(--root "$ROUND" --pilot "$PILOT" --archive "$DONOR_F2" --original "$LONG" --private "$CROPS")
python -B -m pointer_posterior.crop.run "${args[@]}" > measured.json
receipt=fdda6369b4509ebc61c4575177ea469e3d4962e048898a6fb9007ea4e1076a8a
python -B -m pointer_posterior.crop.run "${args[@]}" --receipt "$receipt" --replay | cmp - measured.json
cmp measured.json pointer_posterior/crop/f2-8954.json
python -B -m pointer_posterior.crop.audit --short "$CROPS" --long "$LONG"
```
