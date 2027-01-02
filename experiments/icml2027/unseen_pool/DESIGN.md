# When a word is new, does feedback help identify it?

[Original pool comparison](../competition/README.md) · [Training design](../competition/DESIGN.md) · [Linear memory](../prefix_ridge/DESIGN.md)

## Why look inside the group?

A reader can assign better probabilities to previously unseen words
by shifting probability away from earlier words. It can also rank the
unseen alternatives better. A decrease in their combined loss does
not distinguish the two effects. We measure both. An unseen word in
this experiment is a **token ID absent from the visible prefix** of
the particular document. It can be common in training.

Fix this analysis before computing the new contrasts. Use exactly
the 64 familiar F2 development histories, in the original interleaved
order, scored at step 11,778, with both internal queries. The known
first-occurrence subset is 1,240 of 16,384 targets. The S lists and
fitted O, F and U results on these histories are known. No additional
training, model selection, new examples or access to confirmation.

## Intervention

Keep the full 16K neural scores, keys and targets unchanged. Build the
same single S lookup on each of two external histories, either the
last 4,096 positions or all 16,384 positions including the 256
scored tokens. Crop and relabel the lookup dictionary with the
[existing adapter](../sketch_intervention/__init__.py). At a given
target the longest history includes only the earlier accepted IDs.
Older information can still reach *both* arms through the neural
model. Any interaction concerns the incremental external lookup.

Use S, separately fitted one-step O and two-step fixed-pool F, and
the fitted two-step U. Keep lists fixed within a width. Under U's
parameters, let p0 and p1 be the listed probabilities before and
after the first state update, s their respective sums, and m the
sum of probability times the input embedding. The unlisted group
contributes a zero vector and remains in the normalizer.

| Code | Second pooled vector | Refreshed information |
|---|---|---|
| B | m0 | Neither |
| M | (s1 / s0) m0 | Total probability on the list |
| D | (s0 / s1) m1 | Relative probabilities within the list |
| U | m1 | Both |

Keep h, the first state update, recurrence, output head, candidates
and all U parameters fixed across these four cases. Only the vector
passed to the second update changes. This control isolates a computation
inside U. Compare separately with O and F to assess independently
trained alternatives.

## Accounting for every unseen ID

After constructing the forecasts, classify targets by prior occurrence
in the **full** history using [these groups](../history_profile/__init__.py).
Keep that label fixed across all seven paths and both widths. Every
globally unseen listed ID belongs to the native top 15. Verify that the
two widths have identical listed unseen rows, IDs and native scores.

For a prediction q and the set of unseen IDs A, define

~~~text
full loss on a first occurrence   = −log q(y)
group loss                        = −log q(A)
conditional loss                  = −log q(y) + log q(A)
~~~

Compute q(A) as the sum of listed unseen probabilities and the remaining
unseen probability. Begin with the unlisted native probability, subtract
all unlisted previously seen probabilities from the full dictionary
and multiply by the forecast's inverse normalizer. Independently start
at the archived total unseen probability, adjust the precision of the
listed known atoms and remove listed new atoms. Reconcile those residual
estimates within 2.1 × 10⁻¹⁰. Check that seen plus unseen is one to
2 × 10⁻¹². A listed-only calculation would miss the unseen tail.

The native dictionary stores FP32 log probabilities. Compute lower
and upper residuals using the halfway boundaries to adjacent FP32
values, allowing 2.1 × 10⁻¹⁰ for normalization discrepancy. Intersect
with the feasible residual range. Clamp the estimate to that range
only if the interval permits it. Record each clamp. Require a positive
lower limit on every scored first occurrence. Report the worst absolute
change of each group loss under this sensitivity calculation. Conditional
loss moves by the same amount with opposite sign. Treat conclusions
within four times the maximum sensitivity of a decision boundary as
unresolved. Keep the original statistical checks visible.

## Independent controls

- Reproduce original full-history S, O, F, B and U forecasts and match
  the recorded input and target digests. Use all histories, including
  histories with no first occurrences.
- Independently reconstruct B and U by crossing the two inputs. Require
  exact greedy choices and agreement within 2 × 10⁻¹² on the numeric
  outputs. Verify chronology at the existing seven suffix cutoffs on
  the first history and one rotating cutoff on each other history.
- Use the separately frozen linear memory T, A and P as a negative
  control after its own protocol is complete. The three use the same
  coefficients. Their read features vanish for any never-seen ID.
  Their group masses may differ, but their conditional losses on those
  IDs must agree to 2 × 10⁻¹². They are outside the inferential family.
- Verify the same 64 records by replay and independently check the
  aggregate intervals before publishing. A failed input or numerical
  check blocks interpretation.

## One simultaneous family

For each of S, O, F, B, M and D subtract U. Positive values favor U.
Compute each difference at 4K, at 16K and as 16K minus 4K. Report
all-target mean loss and the first-occurrence means for raw loss,
group loss and conditional loss. This gives 6 × 3 × 4 = 72 effects.
Report greedy counts descriptively. The primary contrast is

~~~text
(B − U) at 16K minus (B − U) at 4K, conditional loss only.
~~~

Use 20,000 draws of 16 whole histories within each of four domains,
PCG64 seed 177313, shared across all effects. In each draw divide the
summed loss by the summed target count, using the resampled first
count for first-occurrence effects. Retain empty-domain contributions
in a draw with a nonzero overall count. An undefined denominator
invalidates the analysis. Use pointwise percentile limits and a
simultaneous two-sided 95% band based on the maximum absolute centered
difference divided by its bootstrap standard deviation. Constants
remain descriptive.

Require a mean gain of at least 0.010 nats per first occurrence and
a strictly positive simultaneous lower bound on **each** of the
primary contrast and B − U, O − U and F − U at 16K on conditional
loss. Do not replace a failed primary comparison with a different
metric. Even a positive result concerns the reused development panel.
It cannot establish reasoning, unseen concepts or transfer to 524K.
