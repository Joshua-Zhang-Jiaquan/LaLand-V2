# H/L recovery and upper model audit

2026-12-25 11:11 UTC · [Pilot results](README.md) · [Exact trainer](../../experiments/hl-nex-pilot/README.md) · [Original snapshot](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/68b2ce422891c9d8d325afe5b39456221e8cae91e144339932f2ce3335fa67de)

[**Training team response on H gradients, feedback and scaling**](RESPONSE.md)

**Recovery confirmed through step 1,507.** The original snapshot documented a successful profile but contained no post-restore training rows. Candidate I has since restored step 1,250 on eight H100s, repeated the 11 unsaved updates and completed step 1,262, where K had run out of memory. **Step 1,500 is saved.** Both weight files and all eight optimizer shards passed checksum verification. The next scheduled save is 1,750.

The run has logged **1,507 of 3,815 steps (39.50%)**, covering 790,102,016 positions. At 1,262 training CE was 4.13245 and estimated peak board usage was 72.563 GiB. That CE is for one training batch. The latest development CE is **3.912572** at step 1,500.

## What the saved results establish

The pilot contains 542,653,449 parameters. The L-only foundation reached 4.3668 mean development CE after 954 updates. The H/L checkpoint reached 4.0682 at step 1,250, with 655,360,000 positions saved (32.77% of the 2B target). This 6.84% reduction spans 155,189,248 additional training positions. English, Chinese, math and QA all improved on the same 32 development windows. Each domain receives equal weight. The effect of H alone remains unmeasured. QA is token loss on QA text. Zero-shot performance and comparisons with larger models remain unmeasured.

## How much signal reaches H?

![Gate magnitude and pre-clip H gradient over the retained H/L trajectory](upper.svg)

The logged gate magnitude started at **0.00024999** on step 955. It **peaked at 0.02341561 on step 1,091** and fell to **0.00357829 at step 1,250**. At the new step-1,500 checkpoint it was **0.00001854**. It measured 0.00004881 at step 1,507. The value approached zero at step 1,496 and rose again. The absolute magnitude cannot show a sign change. The gate ramps over 200 updates and reaches full scale at step 1,154. The [trainer](../../experiments/hl-nex-pilot/overlay/laland/hl_train.py) logs the absolute scalar after the optimizer step multiplied by that scale. The [forward pass](../../experiments/hl-nex-pilot/overlay/laland/hl_model.py) multiplies the projected plan by the signed hyperbolic tangent of the gate and the ramp. The logged magnitude alone cannot determine the size or usefulness of the added signal.

| Steps | Median gate | Median H gradient | Median L gradient | Median interface gradient |
|---|---:|---:|---:|---:|
| 955–1,004 | 0.00630997 | 0.00098079 | 0.46673422 | 0.00105445 |
| 1,201–1,250 | 0.00486882 | 0.00008539 | 0.43853675 | 0.00191361 |
| 1,251–1,300 | 0.00266043 | 0.00005416 | 0.49342683 | 0.00223548 |
| 1,458–1,507 | 0.00008821 | 0.00001236 | 0.46628742 | 0.00164685 |

**Median H gradient norm fell 91.29%** between the first and last 50 updates of K's 296 retained H/L updates. The L and interface gradients do not show a comparable decline. H gradients remained small after recovery. These are pre-clipping L2 norms. [Parameter ownership](../../experiments/hl-nex-pilot/overlay/laland/hl_objective.py) assigns only `high.layers.*` to H and tracks the interface separately. A nonzero gradient confirms activity. Its size alone cannot establish a quality gain or collapse.

### Follow-up tests

1. **Paired zero-gate evaluation.** Score the same step-1,250 weights on identical development windows with full feedback and `zero_gate` using [evaluation controls](../../laland/hl_evaluate.py). Hold masks, initial state and draws fixed. Calculate CE with the gate disabled minus full CE. Positive values favor feedback. Repeat on a later saved checkpoint to see whether the effect changes.
2. **Equal-token L-only continuation.** Start with the L weights and optimizer state at 954. Replay the same 296 updates through 1,250 with the same data order, seed, masks, L learning rates and global batch. Compare L-only CE minus H/L CE. Report compute and wall time separately.

For each test, report per-domain differences and their equally weighted mean. Use paired resampling of whole documents within domains for 95% intervals, keeping pieces of each document together. A small development split and one training seed limit generalization. The [follow-up experiments](../hl-nex-controls/README.md) have been submitted. Their results are reported separately.

## Memory and recovery evidence

| Run | Throughput | Default threshold exceeded | Pilot memory check | Peak reserved | Peak board estimate |
|---|---:|---:|---:|---:|---:|
| K including replayed tail | 36,871 positions/s | 306/307 | 307/307 | 71.256 GiB | 72.845 GiB |
| I profile after warmup | 36,550 positions/s | 99/100 | 100/100 | 70.908 GiB | 72.495 GiB |
| I continuation | 36,745 positions/s | 241/257 | 257/257 | 71.250 GiB | 72.835 GiB |

The default [release check](../../laland/hl_release.py) caps PyTorch reservations at 70 GiB. The original review correctly counted 99 exceedances across 100 timed profile updates after 20 warmup steps. The [training-side check](../../experiments/hl-nex-pilot/overlay/laland/hl_release.py) for eight-GPU pilots requires the peak reservation to be at most the estimated board peak, which must be at most 73 GiB. Other layouts retain the default check. The table applies both rules to completed rows for comparison. The board metric combines peak reservation with an estimate of memory outside PyTorch. The pilot also sets a separate 71.25 GiB per-process allocator limit.

K failed when a worker requested another 3.79 GiB in backward. Its recorded peaks exclude that failed allocation. I lowered activation retention from 46 to 40 GiB and the live-memory threshold for CE caching from 59 to 54 GiB. Passing step 1,262 establishes recovery for that batch. The small remaining margin and variation across batches leave a risk of another OOM.

The [training log](training.csv) records the restore marker at 1,251. The replay matches the discarded tail in step, source counts, active targets, total positions per step and both learning rates. This checks the schedule at the counter level. Floating-point results can differ after regrouping batches. Progress excludes the discarded 5,767,168 positions, screens, probes and profiles.

## Reproduce the checks

All nine entries in the original snapshot's checksum list passed. From this directory, run `sha256sum -c SHA256SUMS` for the updated files and `python audit.py` for the [CSV calculations](audit.py). The chart uses per-step gate magnitude and a trailing 20-update median of H gradient norm. The table uses 50-update windows. The last window ends at the latest logged step.
