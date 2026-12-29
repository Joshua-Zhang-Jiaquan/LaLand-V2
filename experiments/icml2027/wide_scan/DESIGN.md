# Can higher precision make surviving subtraction reliable?

In the [H100 probe](../../../results/icml2027/qualification/MEMORY.md), the high-contrast and adversarial checks failed even though the final mixed read changed very little. [Positive exclusion](../positive_tile/README.md) fixed these constructed inputs on CPU with extra computation. A simpler possibility is to keep the original correction structure with wider arithmetic. We are testing that hypothesis before selecting any replacement. No production code, training release, screen rank or advancement gate changes here.

## Two precision choices

The latest page is excluded before subtraction. For each older selected page, subtract its original write transported through all subsequent forget factors, including those of every selected page. Accumulate the recurrence, log prefixes, transported coefficients and difference in FP64. Return an FP32 residual and the same exact tokens as the [original reader](../architecture/memory.py). No full archive of per-page state matrices. Compare two choices for independent per-page contractions.

* **Wide state** retains the original FP32 feature map and contractions. Widen both the accumulated page and its reconstruction before weighting.
* **Wide state and pages** evaluates the features and contractions in FP64 too. Even this variant can lose small residuals. The code flag `exact=True` designates the wider contractions. Neither variant performs exact arithmetic.

Keep the same raw pages and prefix-only retrieval addresses. Accept positive write factors, forget factors from the model's 0.8 floor to one and each optional gate independently. Test invalid inputs, multiple cuts, missing slots, padding, exact outputs, gradient isolation and streaming.

## Numerical comparisons

1. Use the [47 public CPU fixtures](../positive_online/numerical.json) including the original failures and distant keys. Compare one cut and a series of two-page cuts. Exclude promoted writes directly in the [FP64 reference](../numerics/exclusion.py). Measure mass error before the clamp, state error, K/V and gate derivatives, maximum mixed read error and mixed gradients. Reuse the earlier probe seeds and thresholds of zero nonpositive feature or query masses, maximum relative query mass error below 5 × 10⁻⁶, K/V gradient relative L2 below 5 × 10⁻⁶ and maximum absolute mixed read error below 10⁻⁶. Also report individual derivative errors and leakage on excluded writes. Record every failure.
2. Separately stress log-prefix differencing with constant forget factors in scalar arithmetic at 4, 64, 1,024, 4,096, 8,192, 16,384 and 32,768 pages of 16 tokens. A 64-dimensional query favors the two promoted older pages. Use first coordinates +8 for the query and these pages, −8 for all others, and zeros for the remaining coordinates. Set forget logits to −10, low writes to −12 and the two strong writes to +8. Compare chronological FP64 accumulation with difference-of-log-prefix correction, direct powers for short ages and explicit positive omission to an independent high-precision sum. Show relative errors for the sensitive coordinate and the query separately. A scalar stress case at a large page index cannot establish model recall or device behavior.
3. Repeat each numerical analysis in two new processes. Reproduce the original reference scores or explain any disagreement. Report any failure to achieve the thresholds, including cases where an aggregate conceals an unstable coordinate. Passing the short fixtures alone is insufficient for deployment.

## CPU cost

Repeat the [24 generated timing conditions](../positive_tile/DESIGN.md) with one 64-wide head, 64 or 256 pages, cuts of 8 or 64 pages, additive or doubly gated, uniform, recent or repeated addresses. Compare the original surviving reader, positive batched tiles, wide state and wide state with wide pages. Reuse all inputs, one scalar probe and the first backward. After untimed validation, use eight cyclic rotations with a single CPU thread in each of two independent processes. Retain all per-method timings, process medians and non-input, non-output saved storage from an untimed inspection, separately from peak memory. Report ratios to the original and positive batched readers. Verify exact lanes and compare state and each input gradient against positive batching within 3 × 10⁻⁵ relative L2 on these ordinary generated inputs.

Report CPU costs even if a precision method fails a numerical check. These measurements exclude retrieval, full model execution, power, multi-device scheduling and GPU kernels. No new use of training, development, confirmation or test examples.
