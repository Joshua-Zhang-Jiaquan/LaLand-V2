# Does associating distant keys with particular values help prediction?

Register before examining final measurements. This exploratory mechanism study requires the complete [matched endpoint](../remote_endpoint/DESIGN.md) on F2 at 11,778, seed 42. Run a **separate** single-thread CPU BF16 replay after validating its checkpoint, private receipt, ordered histories, controls and aggregate. Keep the same 40 constructed development histories, adjacent reciprocal pairs within English and Chinese, and 256 causal targets each. No new training, standalone evaluation, held-out access or selection.

## Remove one dependence

Use absolute positions in the 524,288-token view. Use either the intact opening or the same partner exchange over [0, 258048). The recipient supplies everything thereafter, including the 4,096-token guard. All eight blocks use the same ordered recent addresses from the 262,144-position lookup, shifted by 16,384 pages. Force these **before** excluding exact pages from the background. Keep the most recent page, two queries, decoder counts and all weights. Score vocabulary loss with the direct pointer disabled, without an extra continuation index.

For each KV head record the additive opening state [V, z]. For each token the writer contributes the outer product of its positive feature vector and [value, 1]. The final column z counts feature mass. The key map concatenates two softmax vectors scaled by sqrt(d/2), so its sum is sqrt(2d) for every token. There is no separate constant key coordinate. Set

    mean = sum_rows(V) / sum_rows(z)
    V_flat = z × mean

Here the second line is an outer product. In exact arithmetic the mean equals the ordinary per-head value mean. This preserves both marginals and the mass for any fixed query. It removes variation in the opening's **normalized value** with that query. Remote keys still affect relative mass, and later queries can change.

The additive F2 writer produces later keys and values from clean IDs and a local encoder independent of its accumulator. At the end of prefill add V_flat − V to the numerator of both the inclusive and preceding-page states, with FP64 arithmetic rounded once to FP32. Keep every mass column bitwise. This specifies arithmetic at the read boundary and avoids a second tail pass. It is algebraically equivalent to replacing the opening before later writes. Rounding after each writer chunk could differ. The guard's early writes can still reflect the opening. All exact positions lie after the guard.

## Decision and audits

Let N and P denote native and factorized NLL with the same forced addresses and pointer off. Let I denote intact and D exchanged. Positive values favor the following claims.

1. N(I) − P(I) measures harm from the association on intact histories.
2. [P(D) − P(I)] − [N(D) − N(I)] measures improvement in discrimination of the original opening.

Require both lower simultaneous 95% bounds strictly positive for the joint claim. Center the two paired bootstrap estimates at their observed means and take the 95th percentile of the larger absolute error for a common radius. Use 10,000 shared draws with NumPy PCG64 seed 42, resampling ten whole pairs per language with replacement, averaging both directions and weighting pairs equally. Decisions use all targets. Report pointwise intervals, language means and first versus later slots descriptively. Also report P(D) − P(I) and the same-checkpoint short pointer-off loss minus P(I). An interaction alone cannot establish useful distant information.

Reproduce all ordered addresses, native forced pointer-off losses and disabled-linear controls on every pair. With the linear paths disabled require identical decoder inputs and losses under exchange. On the first pair per language, verify all four interventions by independent direct prefill and reconstruction of opening writes, check the value mean and mutate future labels including the current slot. Abort on discrepancy. Keep records private and publish aggregates only. Packed streams, possible implicit copying, BF16 sensitivity and one trained seed limit inference. A result here cannot establish long-document reasoning, generalization, serving speed or eligibility to scale.
