# Checking value cancellation during exclusion

An exploratory CPU experiment, designed after observing a [missed value](../mass_replay/README.md) despite a correct denominator. Do not alter the registered recurrence, dispatch, training or datasets. No timing or accuracy inference on accelerator hardware.

## Intervention

The reference is the existing single-row selective replay, including its test when a background has at least one page left and any residual mass coordinate is at most 1/16 of the mass before older page removal. Add one value check. Let `A` be pre-subtraction mass, `B` the residual mass, `V` the maximum absolute selected older-token value in the corresponding head, and `P` the pre-subtraction numerator in one feature. Request repair when either

1. `2^(-24) * max(abs(P)) >= 1e-4 * B` for any feature, or
2. `2^(-24) * V * max(A - B, 0) >= 1e-4 * B` for any feature.

Only add the value check when the background is nonempty and at least one valid older page is being subtracted. Discard null slots and the recent page. The first test is insensitive to equal and opposite selected values. The second uses nonnegative coefficients and the visible selected bank. With exact masses it bounds the absolute sum of selected contributions. A rounded mass difference may itself lose precision. The constant is the FP32 unit roundoff. The scale is a heuristic inspired by the existing numerical tolerance. It is not a bound on cumulative error. Never backpropagate through a decision. Compare mass only, both alarms, and always-positive exclusion. The ordinary paths share the same immutable history, pages and cuts. Charge the extra reductions and the same deferred replay cost.

## Fixed panel

* Include the original zero-versus-24 example as a known design input. Use uniform keys and vary the promoted value over powers of two, positive and negative sign, one large removed page or two opposed pages, and segment boundaries. Fix exponents 0, 8, 12, 16, 20, 22, 24, 26 and 30. Evaluate cuts (8), (2, 6), (4, 4), and (2, 2, 2, 2). Select pages 0 and 4 at boundary 6, keep page 5 in the recency bank, and omit page 6 and later from the read. For the retained-only variant place the opposite large values on retained pages 1 and 3. Compare with explicit omission in FP64. Report errors in the retained value and mass separately, alarm counts and misses. Include a second scenario with large values only on retained pages. A positive mass is insufficient to guarantee signed numerator stability even when all omitted pages are zero. Include a future-only change, an empty background and a late first alarm.
* Repeat the earlier 47 stress fixtures and the 32 ordinary, delayed and frequent timing cases. Report mismatches, trigger counts and forward and first backward costs. Use the original inputs, six orderings of three treatments (mass-only repair, mass plus value repair and always-positive) and two complete timing repetitions. No new sweep cutoffs after looking at results. Keep the failed cases visible.
* This experiment cannot select a screen, upgrade a trained model or establish a natural error rate. Its intended use is to assess the reliability and overhead of a cheap diagnostic before considering a hardware implementation.
