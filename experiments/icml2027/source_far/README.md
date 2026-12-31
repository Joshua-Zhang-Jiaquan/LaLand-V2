# F2 responds to the distant prefix through its linear state

[Updated evidence at step 10,882](#step-10882) · [Paired change](evidence/change-10882.json) · [Independent check of 111 contrasts](evidence/check-change-10882.json)

The **original isolation control failed**. An extra 256-token buffer, fixed after a small synthetic failure and before scoring this panel, resolved the discrepancy on every block. With the buffer and the copy head disabled, substituting the distant prefix increased loss by **0.00446 nats per token** [0.00200, 0.00692] with the additive memory path active. The increase was exactly zero when the linear state was disabled as well. The native 65K reader showed **no reliable advantage over 16K** on these continuations.

[Original study](DESIGN.md) · [Boundary check](BOUNDARY.md) · [Feedback control](FEEDBACK.md) · [All results](evidence/step-8954.json) · [Influence checks](evidence/sensitivity-8954.json)

## Evidence and population

This is a mechanism check on 110 uninterrupted source members arranged in 55 reciprocal pairs, from packets scheduled for training at or after update 10,883. The frozen F2 checkpoint is from update 8,954, seed 42. The panel must remain outside model selection. The [source study](../source_65/README.md) fixes all positions, cases, pairs and language assignments. Both experiments use the same 28,160 targets. A single record need not be a coherent text. Results here are separate from the [40 packed development suffixes](../pointer_posterior/crop/README.md).

In the matched intervention, both inputs use ordered addresses selected from the same final 16K and translated to the same absolute positions. The original reader and the donor differ only in their oldest positions. All conditions retain the actual writer. We disable the direct pointer at inference to study background memory. The difference used for isolation subtracts the swap penalty with the linear read disabled as well. Positive differences favor keeping the original distant history.

| Swapped positions | Unchanged end | Negative control | Linear path effect [95%] | Interpretation |
|---:|---:|---|---:|---|
| 49,152 | 16,384 | 1 of 880 blocks affected | +0.00465 [+0.00224, +0.00707] | Fails isolation |
| 48,896 | 16,640 | 0 of 880 blocks affected | +0.00446 [+0.00200, +0.00692] | Buffered control passes |

The unbuffered negative control differed by as much as 0.17809 nats on one target. Its declared threshold was 0.00002. The only affected block was also the only one with a selected page in the first 255 tokens of the retained text. The writer's local mixer can bring changed content into those pages. With the buffer, stored decoder inputs and the negative-control losses agreed exactly. Even the first target is 16,385 positions past the last changed token. This validates the specific intervention. Style, frequency, local conventions and indirect copying could all contribute to the effect.

## Where the result holds

| Domain | Pairs | Buffered linear effect |
|---|---:|---:|
| English | 16 | +0.00303 |
| Chinese | 7 | +0.00518 |
| Math | 16 | +0.00384 |
| QA | 16 | +0.00618 |

All estimates use the same 10,000 resamples of whole reciprocal pairs within domain, weighted by domain sample size. The first-token estimate was +0.00351 [−0.00886, +0.01595]. Later tokens gave +0.00449 [+0.00199, +0.00694]. On the 869 blocks without a full earlier literal match, the mean was +0.00444. Partial repetition remains possible.

In additional descriptive sensitivity checks, 36 of 55 pair means were positive. The point estimate ranged from +0.00407 to +0.00481 when removing any one pair, and from +0.00375 to +0.00504 when removing any one domain. Equal weighting of domains gave +0.00456. These are influence measures, without confidence limits or correction for multiple comparisons.

## Does using more context improve language modeling?

| Contrast on F2 | Mean [95%], nats per token |
|---|---:|
| 16K minus 65K, native | −0.00103 [−0.02181, +0.01953] |
| 16K minus 65K, pointer disabled | −0.00336 [−0.00493, −0.00166] |
| 16K minus 65K, same local address choices | −0.00162 [−0.00281, −0.00033] |
| Buffered swap penalty, native | +0.00648 [−0.01400, +0.02659] |
| Buffered swap penalty, local addresses with pointer | +0.00377 [+0.00150, +0.00599] |
| One read minus two reads, native 65K | +0.00013 [−0.00009, +0.00036] |
| Additional benefit of the second read at 65K over 16K | +0.00021 [−0.00012, +0.00053] |
| Additional buffered swap penalty from the second read | +0.00004 [−0.00036, +0.00042] |

The second-read contrasts disable the residual query after training in the same F2 model. A difference between separately trained F1 and F2 also includes changes to all learned weights. The positive effect with a fixed local read shows that information traverses the linear state. It leaves the more important predictive and computational advantages unresolved. A donated prefix can introduce a mismatch even if cropping it out is competitive.

## Verification

The study resumed from 53 complete pairs after a local process interruption. The ordered digests matched all 53 records. All native 16K and 65K per-target reference losses matched the earlier archive, with and without copying. Two aggregate replays agreed byte for byte. The [independent check](audit.py) read the authenticated pair arrays, reconstructed 37 signed contrasts in three token strata and indexed resampled pairs directly. All 111 estimates, intervals and domain means agreed to 10⁻¹². It separately recovered both control outcomes.

From `experiments/icml2027`, provide the original [training-side source archive](../source_65/README.md) and a separate private store. The recorded aggregate can be replayed against a complete private store.

```bash
set -euo pipefail
args=(--root "$ROUND" --pilot "$PILOT" --step 8954 --records "$SOURCE_PRIVATE" --private "$FAR")
args+=(--profile window_gain/evidence/windows-8954.json --report source_65/evidence/step-8954.json)
args+=(--expected 579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073)
receipt=6fc3f3cbc431050cacea18232d230c71142e40212aca583e9fae6c35c21e3235
python -B -m source_far.run "${args[@]}" --receipt "$receipt" --replay | cmp - source_far/evidence/step-8954.json
python -B -m source_far.audit --private "$FAR" | cmp - source_far/evidence/sensitivity-8954.json
```

## Step 10,882

The [end-of-stage checkpoint](evidence/step-10882.json) responds to the identity of the distant prefix. The original unbuffered control again failed on one of 880 blocks. Its largest absolute difference was 0.09980 nats. Preserving an extra 256 tokens reduced both bank mismatches and loss mismatches to zero with the linear and pointer paths disabled. With the linear path restored, local addresses fixed and the pointer still off, exchanging the first 48,896 tokens raised loss by **0.00555 [0.00300, 0.00804]** nats per target.

| Quantity in nats per target | Step 8,954 | Step 10,882 | Paired change [95%] |
|---|---:|---:|---:|
| Isolated distant identity with buffer | +0.00446 | +0.00555 | +0.00110 [−0.00061, +0.00294] |
| Native 16K loss minus 65K loss | −0.00103 | −0.00308 | −0.00205 [−0.00411, −0.00026] |
| Native penalty from exchanging the distant prefix with buffer | +0.00648 | +0.00553 | −0.00096 [−0.00341, +0.00153] |
| Extra contribution of the second query at 65K versus 16K | +0.00021 | −0.00002 | −0.00023 [−0.00070, +0.00024] |

The [paired changes](evidence/change-10882.json) suggest the longer native prefix grew somewhat less useful relative to the shorter one. At step 10,882 the native 16K minus 65K interval was [−0.02427, +0.01767]. The native exchange interval was [−0.01525, +0.02580]. The isolated response does not establish an overall advantage from longer context. It could depend on style or recurring source vocabulary. The [influence analysis](evidence/sensitivity-10882.json) found 40 positive and 15 negative pair effects for the isolated response. Removing one domain at a time leaves positive averages between 0.00353 and 0.00629. These are additional checks of a single training panel.

The local computation resumed after a host memory interruption. The previously verified 29-pair prefix matched. The final 55-pair archive reproduced the aggregate exactly. An independent direct calculation verified 111 means and interval pairs per checkpoint and 111 changes. The change check subtracts aligned token losses before constructing effects and bootstrapping whole reciprocal pairs. The registered analyses use the same 28,160 targets, ordered pairs and 10,000 paired draws at each endpoint.

~~~sh
python -B -m source_far.audit --step 10882 --private "$LATER" \
  | cmp - source_far/evidence/sensitivity-10882.json
python -B -m source_far.audit --step 10882 --private "$LATER" --change-from "$EARLIER" | cmp - source_far/evidence/check-change-10882.json
~~~
