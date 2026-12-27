# How much of H reaches L?

[Final training comparison and decision](FINAL.md) · [Matched endpoint data](paired3815.json)

December 27, 2026 · [Paired endpoint](ENDPOINT.md) · [Evaluation method](../../experiments/hl-nex-pilot/milestone/README.md#how-much-feedback-enters-l)

**Feedback fell from 0.10756% of L's midpoint RMS at step 1,250 to 0.000397% at 3,815, a 99.63% reduction.** The gate crossed zero between the sampled checkpoints. The projection had substantial amplitude before gating. The learned multiplier suppressed nearly all of it. The implementation checked the addition of the projected guide to L on every scored batch.

| Step | L midpoint RMS | Projected plan RMS | Signed gate multiplier | Gated plan RMS | Gated / midpoint |
|---:|---:|---:|---:|---:|---:|
| [1,250](feedback-1250.json) | 0.901138 | 0.270880 | +0.00357828 | 0.000969286 | 0.10756% |
| [2,000](feedback-2000.json) | 0.866381 | 0.225861 | −0.00015680 | 0.000035414 | 0.00409% |
| [3,815](feedback-3815.json) | 0.770127 | 0.245347 | +0.00001246 | 0.000003057 | 0.000397% |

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
| 3,815 | Disable feedback | −1.25 × 10⁻⁸ | [−5.23, +2.80] × 10⁻⁸ |
| 3,815 | Shift plan | −2.24 × 10⁻⁸ | [−6.36, +1.44] × 10⁻⁸ |
| 3,815 | Disable archive read | −2.67 × 10⁻⁸ | [−6.33, +0.50] × 10⁻⁸ |

At 3,815, full FP32 CE was 3.22416364 and all three intervention intervals include zero. [The independent BF16 run](gate3815.json) also found no clear feedback benefit. Both evaluations used exactly the same 196 pieces from 165 documents, with identical active masks. CPU and H100 absolute scores use different precision, so each contrast is computed within its own backend.

Full CE was 4.06820062 at 1,250 and 3.70239823 at 2,000. At 1,250 disabling feedback slightly improved FP32 CE. At 2,000 all three intervals include zero. Effects at this scale are sensitive to floating-point rounding. At steps 1,250 and 2,000 the full and disabled-gate scores reproduced the prior CPU sweep for every domain in each of 32 windows. Intervals use 10,000 paired document resamples within domains and describe one seed. The three comparisons are exploratory.

These results support a weak feedback pathway on this development panel. They cannot establish whether H affected optimization during training. The independent L-only continuation tests that question.
