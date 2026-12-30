# LaLand-V2 development results

[Experiment protocol](../../PLAN.md) · [Dated updates](STATUS.md) · [Paper draft](../../paper/icml2027/main.pdf)

**36 of 38 screens have verified endpoints.** The [six objective runs](objective/README.md) chose the training loss. The table includes the other 30 completed variants. Each used eight H100s, seed 42, 512 updates and 268,435,456 positions. Their combined scheduler bill including the six objective runs was 74.32 H100-hours. Pilot, additional evaluation, active and queued jobs are excluded.

## Which results lead at equal positions?

| Measurement | Best observed development value |
|---|---|
| Lowest causal 16K NLL | [S35](screens/s35-window-s42.json) (6.0480) |
| Most exact linked answers | [S22](screens/s22-persistent-s42.json) (245/512) |
| Highest net single-key recovery | [S27](screens/s27-flat-s42.json), [S28](screens/s28-flat-loop-s42.json) (11/40) |

These leaders use one training seed. The [nomination rule](../../experiments/icml2027/nomination/README.md) uses a complete roster, qualified profiles and separate classes for single-pass and repeated state updates. A positive 4K minus 16K NLL means the longer prefix helped on the same suffix. Single-key net subtracts exact recoveries after removing evidence. The two languages each have 20 trials.

## Published 16K screens

| Screen | 16K NLL ↓ | 4K − 16K ↑ | Linked exact / 512 | Net EN / ZH | Profile positions/s | H100-hours |
|---|---:|---:|---:|---:|---:|---:|
| [s07 evidence](screens/s07-evidence-s42.json) | 7.5768 | -0.0018 | 0 | 0 / 0 | 416,551 | 1.951 |
| [s08 pointer](screens/s08-pointer-s42.json) | 7.4289 | -0.0763 | 0 | 0 / 0 | 416,769 | 1.951 |
| [s09 forget](screens/s09-forget-s42.json) | 7.6144 | -0.1296 | 0 | 0 / 0 | 412,664 | 1.944 |
| [s10 write](screens/s10-write-s42.json) | 7.4041 | -0.0882 | 0 | 0 / 0 | 411,781 | 1.978 |
| [s11 gated](screens/s11-gated-s42.json) | 7.4167 | -0.0857 | 0 | 0 / 0 | 414,081 | 1.964 |
| [s12 add-unadjusted](screens/s12-add-unadjusted-s42.json) | 7.7472 | -0.0647 | 0 | 0 / 0 | 420,482 | 1.904 |
| [s13 gated-unadjusted](screens/s13-gated-unadjusted-s42.json) | 7.4455 | -0.0796 | 0 | 0 / 0 | 414,940 | 1.940 |
| [s14 index](screens/s14-index-s42.json) | 7.2916 | -0.1185 | 0 | 0 / 0 | 418,157 | 1.947 |
| [s15 recent](screens/s15-recent-s42.json) | 7.0390 | -0.0035 | 0 | 0 / 0 | 420,940 | 1.918 |
| [s16 linear](screens/s16-linear-s42.json) | 7.4701 | -0.0011 | 0 | 0 / 0 | 421,905 | 1.918 |
| [s17 lexical](screens/s17-lexical-s42.json) | 7.0744 | -0.0117 | 235 | 1 / 3 | 421,739 | 1.938 |
| [s18 subtraction](screens/s18-subtraction-s42.json) | 7.4553 | -0.0993 | 0 | 0 / 0 | 420,160 | 1.922 |
| [s19 uncorrected](screens/s19-uncorrected-s42.json) | 7.5089 | -0.0773 | 0 | 0 / 0 | 420,602 | 1.931 |
| [s20 resident](screens/s20-resident-s42.json) | 7.1924 | -0.0017 | 0 | 0 / 0 | 405,890 | 1.978 |
| [s21 local](screens/s21-local-s42.json) | 7.0249 | -0.0095 | 242 | 2 / 4 | 410,460 | 1.991 |
| [s22 persistent](screens/s22-persistent-s42.json) | 7.0363 | -0.0106 | 245 | 4 / 5 | 411,112 | 2.000 |
| [s23 latent](screens/s23-latent-s42.json) | 7.0571 | -0.0065 | 238 | 1 / 2 | 348,682 | 2.289 |
| [s24 latent-persistent](screens/s24-latent-persistent-s42.json) | 7.0380 | -0.0066 | 229 | 1 / 5 | 348,930 | 2.491 |
| [s25 hl-ar](screens/s25-hl-ar-s42.json) | 6.9662 | +0.0001 | 242 | 4 / 2 | 366,933 | 2.047 |
| [s26 hl-ar-loop](screens/s26-hl-ar-loop-s42.json) | 6.9548 | -0.0131 | 236 | 1 / 5 | 360,934 | 2.118 |
| [s27 flat](screens/s27-flat-s42.json) | 6.9757 | -0.0241 | 217 | 3 / 8 | 417,887 | 2.309 |
| [s28 flat-loop](screens/s28-flat-loop-s42.json) | 6.9672 | -0.0211 | 221 | 4 / 7 | 409,380 | 2.362 |
| [s29 flat-ar](screens/s29-flat-ar-s42.json) | 6.6824 | -0.0253 | 221 | 0 / 7 | 361,071 | 2.302 |
| [s30 flat-ar-loop](screens/s30-flat-ar-loop-s42.json) | 6.6271 | -0.0354 | 219 | 0 / 6 | 357,389 | 2.304 |
| [s31 one](screens/s31-one-s42.json) | 7.0639 | -0.0130 | 243 | 3 / 4 | 417,800 | 1.944 |
| [s32 four](screens/s32-four-s42.json) | 7.0478 | -0.0103 | 240 | 1 / 3 | 410,106 | 1.980 |
| [s33 untied](screens/s33-untied-s42.json) | 7.0671 | -0.0100 | 232 | 1 / 4 | 411,347 | 1.967 |
| [s34 dense](screens/s34-dense-s42.json) | 6.6297 | -0.0466 | 0 | 0 / 0 | 424,391 | 1.773 |
| [s35 window](screens/s35-window-s42.json) | 6.0480 | +0.0000 | 0 | 0 / 0 | 129,725 | 5.056 |
| [s36 linear](screens/s36-linear-s42.json) | 6.7754 | -0.0311 | 0 | 0 / 0 | 404,951 | 1.916 |

No completed endpoint is listed yet for screens 37, 38.

## Interpreting the evidence

The [original pilot](phase-a/README.md#end-of-the-original-16k-curriculum) stopped at its 16K gate. The new comparisons separate [page lookup](screens/CONDITIONAL.md), [prefix order](screens/CONTEXT.md), [state updates](screens/STATE.md), [token decoding](screens/DECODER.md) and [the H/L stack](screens/STACK.md). See the [full screen table](screens/README.md) for the linked task breakdown, activity and memory.

The [hardware and budget report](qualification/README.md) distinguishes synthetic checks from model evidence. None of these 16K screens establishes 524K performance or superiority over an external model.

Regenerate from the repository root with `python scripts/icml2027-progress.py`. Add `--check` for a read-only consistency check.
