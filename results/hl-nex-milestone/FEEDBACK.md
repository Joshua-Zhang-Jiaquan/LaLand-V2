# How much of H reaches L?

December 26, 2026 · [Training comparison](RUN.md) · [Evaluation method](../../experiments/hl-nex-pilot/milestone/README.md#how-much-feedback-enters-l)

**Feedback fell from 0.10756% to 0.00409% of L's midpoint RMS, a 96.2% reduction.** The signed gate also changed sign. The projection had substantial amplitude before gating. The learned multiplier suppressed nearly all of it. The implementation checked the addition of the projected guide to L on every scored batch.

| Step | L midpoint RMS | Projected plan RMS | Signed gate multiplier | Gated plan RMS | Gated / midpoint |
|---:|---:|---:|---:|---:|---:|
| [1,250](feedback-1250.json) | 0.901138 | 0.270880 | +0.00357828 | 0.000969286 | 0.10756% |
| [2,000](feedback-2000.json) | 0.866381 | 0.225861 | −0.00015680 | 0.000035414 | 0.00409% |

RMS pools 130,876 active prediction positions across 768 channels. The signed multiplier is the checkpoint's hyperbolic tangent of the learned scalar times its schedule scale. The training log reports absolute gate magnitude, so the sign is visible only from the checkpoint.

## Development CE interventions

Positive changes favor ordinary H/L. The controls run separately in CPU FP32, starting from the same checkpoint, documents, offsets, masks and fresh state. The shift moves each plan by one slot cyclically within its eight-position block. Removing the archive leaves recurrent computation active.

| Step | Intervention | Macro CE change | Paired 95% interval |
|---:|---|---:|---:|
| 1,250 | Disable feedback | −1.92 × 10⁻⁵ | [−2.85, −1.22] × 10⁻⁵ |
| 1,250 | Shift plan | −3.62 × 10⁻⁷ | [−11.51, +3.50] × 10⁻⁷ |
| 1,250 | Disable archive read | +4.01 × 10⁻⁷ | [−1.87, +8.70] × 10⁻⁷ |
| 2,000 | Disable feedback | +1.47 × 10⁻⁷ | [−1.01, +4.12] × 10⁻⁷ |
| 2,000 | Shift plan | −2.43 × 10⁻⁸ | [−8.10, +2.58] × 10⁻⁸ |
| 2,000 | Disable archive read | −1.82 × 10⁻⁸ | [−1.32, +1.37] × 10⁻⁷ |

Full CE was 4.06820062 at 1,250 and 3.70239823 at 2,000. At 1,250 disabling feedback slightly improved FP32 CE. At 2,000 all three intervals include zero. Effects at this scale are sensitive to floating-point rounding. The full and disabled-gate scores reproduced the prior CPU sweep for every domain in each of 32 windows. Intervals use 10,000 paired document resamples within domains and describe one seed. The three comparisons are exploratory.

These results support a weak feedback pathway on this development panel. They cannot establish whether H affected optimization during training. The independent L-only continuation tests that question.
