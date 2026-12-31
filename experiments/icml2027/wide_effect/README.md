# Ordinary development effects at matched width

Call `wide_effect.summarize(rows, anchor)` with a dictionary per endpoint, each
mapping the F pair, the H pair or all four arms to ordinary development rows.
The caller verifies equal training exposure within each endpoint, the intended
checkpoints, split and scoring protocol. The rows alone carry no training clock.
All inputs must match the same ordered English, Chinese, math and QA inventory,
64 rows each. The inventory commitment covers domain, ID, 16,384-token span,
source and suffix digests, 256 targets and byte count.

Each cell under `effects.{all,first,later}` gives a mean in nats per target,
a paired percentile interval `ci95` and four `by_domain` means. In
`evaluation.development.score_suffix`, the first slot is averaged over eight
32-token blocks. The other 248 targets per document therefore average
`(32 * nll - first) / 31`, subject to rounding in the stored means.

* `A_4K` and `A_16K` are current NLLs. `A_context` is 4K minus 16K.
  The corresponding anchor values use `A_anchor_*`.
* `A_since_profile` and `A_4K_since_profile` give anchor minus current NLL
  at 16K and 4K respectively. `A_context_change` is current minus anchor gain.
* `L_vs_R` is right minus left 16K NLL. `L_vs_R_context` is left minus right
  gain. Positive values favor the left arm. The suffixes `_anchor` and
  `_anchor_context` give the same gaps at the earlier endpoint. `_change`
  and `_context_change` give current minus anchor gaps.

Differences are computed per document before sampling. All contrasts share
10,000 whole-document draws within the four strata with seed 42. With all
four arms, `progression_checked` counts 18 independently recomputed full-suffix
cells checked against `window_gain.progression.effects`. With two arms it is zero.
The intervals describe panel variability conditional on the supplied models.
They cannot establish training-seed reliability or use of context beyond 16K.
