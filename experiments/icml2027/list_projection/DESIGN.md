# How much of the full prediction survives a short candidate list?

[Bounded search](../sketch_trial/README.md) · [Membership accounting](../repeat_support/DESIGN.md) · [Separate learned update](../competition/DESIGN.md) · [Loss rule](../sketch_law/README.md)

## Question and scope

The frozen contextual reader X reduces loss substantially compared
with each bounded reader on the same 64 development histories. A
target can be listed by both without receiving similar probability. It
can also be absent from both while receiving very different amounts of
residual probability. Membership alone does not distinguish these
explanations.

Here we ask a narrower question. If the full teacher were available
at each step, how much of its quality could survive when **only repeated
IDs on the bounded list** can be assigned individual corrections?
We compute a diagnostic distribution using X at every step. It still
pays for X. It supplies no learned replacement, throughput result or
guarantee that a bounded network can infer the corrections.

Commit before the first projected development score. No model fitting,
label-based selection, tuning, new examples or confirmation access.
The earlier development results are known. This analysis and the
ongoing study of learned state updates use the same familiar histories.

## Data and forecasts

Use the original flat F2, seed 42, step 11,778, after 10B training
positions. Keep both neural queries. Use the identical interleaved
English, Chinese, math and QA panel of 64 ordinary histories of length
16,384 with 256 final supplied IDs per history. The panel digest is
`f437ea474c7c73c4ac3ee4ff7ea3d2e1ca56430ec136b69ebcb469181ee38501`.
Preserve the roster, prefix alignment and order of the
[bounded experiment](../sketch_trial/DESIGN.md). Keep X and all four
original fitted readers. S is the primary case because it makes one
64-slot lookup. L, F and R show sensitivity to the address rule. No
choice among the four follows from this analysis.

For each forecast reconstruct native probabilities p and contextual
probabilities q over the first-seen dictionary and one aggregate for
all unseen words. Use the stored native dictionary log probabilities
and the authenticated unseen total. For q, combine the 62 listed
slots, the individual probabilities in its remaining known pool and
its aggregate unseen mass. Keep the unmodified X loss with its own
unseen conditional as the reference. Reconcile reconstructed scores
against the prior endpoint. Every active known word must have positive
mass in both distributions, all padding zero, and both unseen masses
must be positive. Allow at most 1e−10 total mass discrepancy before
renormalization. Report the maximum discrepancy.

For bounded reader B in L, S, F or R, form A from distinct, active
known IDs that received their own candidate score in B. Rebuild its
proposal including any earlier feedback, reservation of the sixteenth
native word, deduplication and ordering. Leading IDs previously seen
in the prefix stay eligible. Put **all unseen IDs**, even leading ones,
in the residual group. This removes some degrees of freedom that B has
for unseen tokens. Therefore a poor result here cannot establish that
B's full support is insufficient. Confirm exact repeated-target and
offered-target flags and the historical scores before interpreting
any contrast.

## Three counterfactual predictions

Let U denote the complement of A. Compute p(U) and q(U) by adding
the unlisted known entries and unseen total directly. Include every
target in the analysis.

* **J** preserves q(i) for each i in A. Every other word receives
  q(U) p(i) / p(U). This is the distribution minimizing forward KL
  from q among forecasts free to assign masses to each singleton and
  to U, with native relative odds in U. The KL chain rule splits the
  objective into the divergence between group totals plus a fixed
  conditional divergence inside U. Matching the totals sets the first
  term to zero. The result need not minimize observed next-token loss.
* **Split** uses the same singleton masses. It instead preserves separate
  q totals for unlisted known words and unseen words, using native
  conditionals in both. Omit an empty unlisted known pool.
* **C** takes J's singleton log corrections relative to the residual,
  `log(q(i)/p(i)) − log(q(U)/p(U))`, clips each independently to
  [−12, 12], leaves the residual at zero correction and normalizes the
  complete law. Report counts and the largest raw and applied magnitudes.
  This diagnostic respects the magnitude limit. It need not be the
  closest distribution inside the box, and the bounded reader's learned
  features need not implement it.

Do all arithmetic in binary64 from the pinned traces. Use the native
conditional for the accepted unseen word only at observation. Never
feed the next token, future dictionary membership, teacher label or
accepted probability into the projection. Require agreement with
dictionary log scores to 1e−5 nats to allow for stored single precision.
Preserve and report tiny negative observed losses down to −1e−5 nats.
Reject larger violations. Require normalization of the projected
forecasts within 1e−10. Verify the three predictions with direct
conditional and tilt calculations and replay the complete receipts
before reducing. Confirm consistency on all 15,144 repeats and 1,240
unseen targets. X's conditional on the unseen tail can differ from
all three projections.

## Paired estimation

Report the four actual reader means, X and all twelve projections.
For each B, take the following eight loss differences in nats per
target. Each masked contribution uses the full 16,384 denominator.

| Difference | Interpretation of a positive value |
|---|---|
| B − C | The constrained teacher assignment improves on B. |
| C − X | Some of the full teacher advantage remains inaccessible to this assignment. |
| (B − C) − (C − X) | More than half of the observed gap is recovered. |
| C − J | Clipping hurts the assigned distribution. |
| J − Split | Separating the unseen mass helps. |
| Split − X | A gap remains after separating the two pools. |
| Split − X on repeats | The remaining known conditional contributes to the gap. |
| Split − X on unseen | Rescoring previously unseen words contributes to the gap. |

The first two differences sum to B − X. The fourth through sixth
sum to C − X. The last two sum to Split − X. Verify all identities
before inference. The unseen component of Split − X is common to
the four lists and is a useful implementation check.

Use one two-sided 95% simultaneous family of 32 differences. Follow
the [paired width analysis](../width_trial/DESIGN.md), with PCG64 seed
177313, 20,000 common draws of whole histories with replacement,
16 per domain, and a maximum absolute standardized deviation over
the variable columns. Fixed columns remain descriptive. Independently
recompute the paired differences and intervals.

## Decision on the next development step

Prioritize learning better scores at fixed addresses if B − C is at
least 0.01 nats and both its lower limit and the lower limit on the
third difference exceed zero. Prioritize testing broader coverage
if C − X is at least 0.01 nats with a positive lower limit and the
third difference has an upper limit below zero. Otherwise report an
unresolved priority. Flag approximate retention only if the upper
limit for C − X is below 0.05 nats. Descriptive columns cannot pass
a decision. Apply the rule to S and report it for each sensitivity
case. No accuracy, compute, distant-evidence or architectural
advantage follows from this decomposition.
