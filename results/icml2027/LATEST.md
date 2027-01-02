# LaLand-V2 development results

[Fourth cycle](cycle-four/README.md) · [Third cycle](cycle-three/README.md) · [Second cycle](cycle-two/README.md) · [First cycle](iterative/README.md) · [Historical finalist comparison](finalists/README.md)

## Latest development evidence

[Additional mass on unseen bigrams](../../experiments/icml2027/new_pairs/README.md) raised loss by 0.001539 nats versus the full copy control. Both splits favored copying alone. Neither path met its distance criterion.

[FP32 scoring of the same packed keys](../../experiments/icml2027/nibble_demo/DESIGN.md) can reverse a near tie on generated arrays. The new check follows rounding differences through word selection and target loss before any trained-input timing.

[A stronger copy control](../../experiments/icml2027/new_pairs/DESIGN.md) takes every matching successor at the chosen length. The added page expert cannot reward a continued bigram seen within any earlier page.

[Earlier-score CPU diagnostic](../../experiments/icml2027/rate_kernel/TABLES.md) verified 1,296 returns. The compiled M implementation took 1.97× the dense CPU time on one query and 4.97× on 258. The key storage advantage has yet to translate to lower compute cost.

[Repeated text across the interruption](../../experiments/icml2027/interruption_repeats/README.md) accounted for the net gain over recent memory. The 23.29% of positions in shared spans of at least five tokens contributed +0.056652 nats. The rest contributed −0.000963.

[The earlier-score clock stopped](../../experiments/icml2027/rate_kernel/INCIDENT.md) when one dense score exceeded the cross-shape error limit. The failure was reproduced twice. The follow-up clock is descriptive only.

[Retrospective repeat analysis](../../experiments/icml2027/interruption_repeats/DESIGN.md) checks how much of the earlier gain is concentrated on long repeated phrases. The labels are computed only after all predictions are fixed.

[A 270,336-token interruption](../../experiments/icml2027/interrupted/README.md) left a mean gain of 0.05569 nats over recent-only memory. The distance criterion failed on split 0. The one-page test stays closed. Both replays used the same 4K neural forecast.

[The compiled reader study](../../experiments/icml2027/rate_kernel/DESIGN.md) fixes the CPU timing comparison with dense scores after the quality decision. It includes query projection and table formation for a single lookup and a batch of 258.

[Mixed-precision keys](../../experiments/icml2027/rate_archive/README.md) passed all five quality checks on 64 development histories. Loss was 2.646919 against 2.639160 with exact earlier scores. The 160-byte code saves 87.5% of earlier BF16 key storage. Total inference cost remains open.

[One page from the prompt](../../experiments/icml2027/prompt_route/DESIGN.md) tests reducing 23 earlier lookups to at most one per prediction. Real use is conditional on the full page posterior passing both splits. Generated tests alone give no quality or timing evidence.

[Constructed interruption](../../experiments/icml2027/interrupted/DESIGN.md) fixes an assignment of 22 distractor openings per history and nine paired controls before scoring. The minimum relevant lag is 274,177 tokens. The neural forecast remains at 4K.

[Selective precision](../../experiments/icml2027/sparse_keys/DESIGN.md) will test a second read at half the key-byte lookups of a complete scan. The controls include reading the first 80 bytes everywhere and refining a fixed fraction without ranking.

[January 2 research decisions](../../LONG_GOAL.md) · [Working paper](../../paper/icml2027/main.pdf) · [Daily evidence](DAY-2027-01-02.md) · [Earlier updates](DEVELOPMENT-LOG.md)

**Keep F2 step 11,778 frozen.** It improved ordinary loss over F1, but
the [difference between 16K and 4K gains](../../experiments/icml2027/terminal_cost/TABLES.md)
was only 0.000009 nats. The [shared 4K evaluation](../../experiments/icml2027/shared_calibration/TABLES.md)
compared calibrated F2 at 1.103 bits per byte with calibrated
Qwen3.5-4B at 0.561 on 16 texts. Keep that gap separate from the
64-history loss in nats. Confirmation and scale transfer remain closed.

| Question | Development evidence | Next comparison |
|---|---|---|
| Which forecast leads? | The [frozen blend](../../experiments/icml2027/query_blend/README.md) reached 2.622 nats on 64 shifted histories. One internal query preserved its gain. | Include both external forecasts in the cost. |
| Is the memory operation cheaper? | [Updating an inverse](../../experiments/icml2027/ridge_inverse_cost/README.md) saved a median 21.5% of CPU time within one operation. | Measure the complete path with neural inference and search. |
| What needs storing? | [40-byte codes](../../experiments/icml2027/dot_code/README.md) lost 0.0444 nats against exact earlier products. | The [160-byte code](../../experiments/icml2027/rate_archive/TABLES.md) lost 0.00776 on those histories. Measure the cost of reading it. |
| When do passages help? | [Ordinary 16K](../../experiments/icml2027/passage_read/README.md) improved on a simpler predictor. At [packed 524K](../../experiments/icml2027/passage_trust/README.md) the unchanged predictor beat early stopping on 19 of 20 pairs. [Adding passages to an aligned archive](../../experiments/icml2027/passage_overlap/README.md) also raised loss on a different cut. | Leave the passage addition off. Require robust gains against both a crop and an exchanged opening. |

The original screen rankings below use a different comparison. The
[complete update history](DEVELOPMENT-LOG.md) preserves the earlier
decisions and links.

## Original screen registry

[Next training round](NEXT-ROUND.md) · [Experiment protocol](../../PLAN.md) · [Dated updates](STATUS.md) · [Paper draft](../../paper/icml2027/main.pdf)

**38 of 38 screens have verified endpoints.** The [six objective runs](objective/README.md) chose the training loss. The table includes the other 32 completed variants. Each used eight H100s, seed 42, 512 updates and 268,435,456 positions. Their combined scheduler bill including the six objective runs was 78.80 H100-hours. Pilot, additional evaluation, active and queued jobs are excluded.

## Which results lead at equal positions?

| Measurement | Best observed development value |
|---|---|
| Lowest causal 16K NLL | [S37](screens/s37-sparse-s42.json) (6.0106) |
| Most exact linked answers | [S22](screens/s22-persistent-s42.json) (245/512) |
| Highest net single-key recovery | [S27](screens/s27-flat-s42.json), [S28](screens/s28-flat-loop-s42.json) (11/40) |
| Highest measured training rate | [S37](screens/s37-sparse-s42.json) (469,385 positions/s) |

These leaders use one training seed. The [nomination rule](../../experiments/icml2027/nomination/README.md) uses a complete roster, qualified profiles and separate classes for single-pass and repeated state updates. A positive 4K minus 16K NLL means the longer prefix helped on the same suffix. Single-key net subtracts exact recoveries after removing evidence. The two languages each have 20 trials.

Only 2 of 32 variants had lower loss at 16K than at 4K. This counts the direction of the change on the same last 256 tokens of each document. Small differences can arise from sampling variation. Longer prefixes and retrieval accuracy measure different capabilities.

On the eight-board telemetry for updates 21–120, **28 of 32** variants averaged above 90% on both GPU busy time and board memory. Across the entire recorded jobs, including startup, validation and saves, **0 of 32** met both targets. Busy time counts running kernels. See the [matrix throughput and memory table](screens/README.md) for the cost of each design.

## Published 16K screens

| Screen | 16K NLL ↓ | 4K − 16K ↑ | Linked exact / 512 | Net EN / ZH | Profile positions/s | H100-hours |
|---|---:|---:|---:|---:|---:|---:|
| [s07 evidence](screens/s07-evidence-s42.json) | 7.5768 | -0.001763 | 0 | 0 / 0 | 416,551 | 1.951 |
| [s08 pointer](screens/s08-pointer-s42.json) | 7.4289 | -0.076318 | 0 | 0 / 0 | 416,769 | 1.951 |
| [s09 forget](screens/s09-forget-s42.json) | 7.6144 | -0.129559 | 0 | 0 / 0 | 412,664 | 1.944 |
| [s10 write](screens/s10-write-s42.json) | 7.4041 | -0.088212 | 0 | 0 / 0 | 411,781 | 1.978 |
| [s11 gated](screens/s11-gated-s42.json) | 7.4167 | -0.085677 | 0 | 0 / 0 | 414,081 | 1.964 |
| [s12 add-unadjusted](screens/s12-add-unadjusted-s42.json) | 7.7472 | -0.064677 | 0 | 0 / 0 | 420,482 | 1.904 |
| [s13 gated-unadjusted](screens/s13-gated-unadjusted-s42.json) | 7.4455 | -0.079626 | 0 | 0 / 0 | 414,940 | 1.940 |
| [s14 index](screens/s14-index-s42.json) | 7.2916 | -0.118482 | 0 | 0 / 0 | 418,157 | 1.947 |
| [s15 recent](screens/s15-recent-s42.json) | 7.0390 | -0.003490 | 0 | 0 / 0 | 420,940 | 1.918 |
| [s16 linear](screens/s16-linear-s42.json) | 7.4701 | -0.001077 | 0 | 0 / 0 | 421,905 | 1.918 |
| [s17 lexical](screens/s17-lexical-s42.json) | 7.0744 | -0.011729 | 235 | 1 / 3 | 421,739 | 1.938 |
| [s18 subtraction](screens/s18-subtraction-s42.json) | 7.4553 | -0.099291 | 0 | 0 / 0 | 420,160 | 1.922 |
| [s19 uncorrected](screens/s19-uncorrected-s42.json) | 7.5089 | -0.077284 | 0 | 0 / 0 | 420,602 | 1.931 |
| [s20 resident](screens/s20-resident-s42.json) | 7.1924 | -0.001692 | 0 | 0 / 0 | 405,890 | 1.978 |
| [s21 local](screens/s21-local-s42.json) | 7.0249 | -0.009469 | 242 | 2 / 4 | 410,460 | 1.991 |
| [s22 persistent](screens/s22-persistent-s42.json) | 7.0363 | -0.010554 | 245 | 4 / 5 | 411,112 | 2.000 |
| [s23 latent](screens/s23-latent-s42.json) | 7.0571 | -0.006549 | 238 | 1 / 2 | 348,682 | 2.289 |
| [s24 latent-persistent](screens/s24-latent-persistent-s42.json) | 7.0380 | -0.006575 | 229 | 1 / 5 | 348,930 | 2.491 |
| [s25 hl-ar](screens/s25-hl-ar-s42.json) | 6.9662 | +0.000125 | 242 | 4 / 2 | 366,933 | 2.047 |
| [s26 hl-ar-loop](screens/s26-hl-ar-loop-s42.json) | 6.9548 | -0.013071 | 236 | 1 / 5 | 360,934 | 2.118 |
| [s27 flat](screens/s27-flat-s42.json) | 6.9757 | -0.024057 | 217 | 3 / 8 | 417,887 | 2.309 |
| [s28 flat-loop](screens/s28-flat-loop-s42.json) | 6.9672 | -0.021066 | 221 | 4 / 7 | 409,380 | 2.362 |
| [s29 flat-ar](screens/s29-flat-ar-s42.json) | 6.6824 | -0.025287 | 221 | 0 / 7 | 361,071 | 2.302 |
| [s30 flat-ar-loop](screens/s30-flat-ar-loop-s42.json) | 6.6271 | -0.035413 | 219 | 0 / 6 | 357,389 | 2.304 |
| [s31 one](screens/s31-one-s42.json) | 7.0639 | -0.013018 | 243 | 3 / 4 | 417,800 | 1.944 |
| [s32 four](screens/s32-four-s42.json) | 7.0478 | -0.010336 | 240 | 1 / 3 | 410,106 | 1.980 |
| [s33 untied](screens/s33-untied-s42.json) | 7.0671 | -0.009973 | 232 | 1 / 4 | 411,347 | 1.967 |
| [s34 dense](screens/s34-dense-s42.json) | 6.6297 | -0.046570 | 0 | 0 / 0 | 424,391 | 1.773 |
| [s35 window](screens/s35-window-s42.json) | 6.0480 | +0.000014 | 0 | 0 / 0 | 129,725 | 5.056 |
| [s36 linear](screens/s36-linear-s42.json) | 6.7754 | -0.031071 | 0 | 0 / 0 | 404,951 | 1.916 |
| [s37 sparse](screens/s37-sparse-s42.json) | 6.0106 | -0.006928 | 0 | 0 / 0 | 469,385 | 1.840 |
| [s38 hybrid](screens/s38-hybrid-s42.json) | 6.0271 | -0.004722 | 0 | 0 / 0 | 310,590 | 2.636 |

## Interpreting the evidence

The [original pilot](phase-a/README.md#end-of-the-original-16k-curriculum) stopped at its 16K gate. The new comparisons separate [page lookup](screens/CONDITIONAL.md), [prefix order](screens/CONTEXT.md), [state updates](screens/STATE.md), [token decoding](screens/DECODER.md) and [the H/L stack](screens/STACK.md). See the [full screen table](screens/README.md) for the linked task breakdown, activity and memory.

The [hardware and budget report](qualification/README.md) distinguishes synthetic checks from model evidence. None of these 16K screens establishes 524K performance or superiority over an external model.

Regenerate from the repository root with `python scripts/icml2027-progress.py`. Add `--check` for a read-only consistency check.
