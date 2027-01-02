# Distilling contextual evidence onto one sparse read

[Scoring bound](../list_projection/README.md) · [Existing one-search reader](../sketch_trial/DESIGN.md) · [Probability model](../sketch_law/README.md)

## Question

A constrained assignment from a contextual model recovered 61.60% of
the gap between S and the contextual model X on an already inspected
64-document development panel. Can the original 40-feature reader learn
some of that improvement from soft targets? At inference every student
makes just one S search of up to 64 postings. The teacher plays no part
in serving. The experiment leaves the query, candidate generator,
neural backbone, lexical features and memory size unchanged.

## Partitions and evidence

Use the original F2 step 11,778 backbone with seed 42 and the original
S address transform. Use only the 192 fitting histories and the 48
training-validation histories from the bounded reader, in their
original order. Each has 16,128 prompt IDs and 256 next-token labels.
Reconstruct teacher targets **only on the fitting histories**. Hold
the 48 histories for a hard-label diagnostic of the frozen fits. Since
fitting texts may overlap with training of the teacher and backbone,
this is a transfer study with no independence claim.

As an input check use only the first previously scored development
document to verify a direct reconstruction against the original teacher.
Do not fit any parameter on it. Freeze student weights before the
training-validation report. Require two identical training-validation
reports before any new development comparison. Use the same 64 ordinary
F2 histories and final 256 positions as the scoring bound. Lock every
arm, fit order and threshold now. No model selection on either panel.
Independent confirmation, the controller comparison and testing stay closed.

## Recover the teacher without changing its evidence

Restore the natural matches at each suffix position from the committed
IDs. Every populated match refers to an ID with a strictly earlier first
occurrence. Look up its log probability in the FP32 native dictionary.
The original match computation converts the scores to FP32 before use.
Read the runner-up log probability from the second native entry. Ignore
unoccupied match slots. Check that changing their filler leaves the
reference probabilities unchanged. Require exact agreement of populated
match features, proposal words, posterior probabilities, remaining
known-ID probabilities and native unseen mass on the first development
document against the archived computation. The conditional distribution
within the teacher's unseen pool is unnecessary for this projection.

On the first fitting document, intervene at seven distinct already
seen suffix targets nearest to positions 0, 15, 16, 31, 32, 123 and 255,
taking the earlier position on a tie and skipping used positions. Replace
the target with a different word already present in the prompt, preserve
the first-occurrence order and update the label probability. This
intervention holds stored neural scores and keys fixed. Require identical
discrete matches, proposals and probabilities through the changed
prediction, allowing absolute probability error at most 10⁻¹².
This checks the teacher adapter and does not check the neural model.
Require exact replay of the fitted targets for all 192 histories.
Do not export individual training examples, supports or coefficients.

## Targets on the fixed lists

Let p and q denote the native and contextual probabilities on the
previously observed IDs. Each also has one aggregate for unseen IDs.
Let K contain the previously observed IDs on the S list, which includes
up to 15 native leaders in addition to posting candidates. Use the
same total-mass normalization as the scoring bound. Set

```
p_tail = 1 − sum_K p
q_tail = 1 − sum_K q
t_i    = clip(log(q_i / p_i) − log(q_tail / p_tail), −12, 12)    for i in K
t_i    = 0                                                     otherwise
```

Form tail sums directly to avoid cancellation. Transfer the **tilt**
to the actual native probabilities used by S. They use full precision
for native leaders while the earlier dictionary used FP32 for every
previously observed ID. Record the discrepancy. Let u include the
same listed-mass adjustment as S and let r denote its unlisted mass.
Form the normalized teacher on the list plus a single residual by
multiplying each uᵢ by exp(tᵢ), leaving r unchanged, then normalizing
once. A zero mass remains zero.

Form a calibration control by replacing all multipliers on K with
their u-weighted mean. This preserves the teacher's total mass on K,
every listed unseen mass and the residual. It retains native odds
within K. When K is empty the teacher and control both equal the
native distribution. The check of candidate-specific information
compares the two students trained with the same mixture fraction.

## Fit the same readout five ways

Use the original S head, a bounded log adjustment of 12 tanh(Xθ/12).
Train with no extra parameters. S is the existing fit on hard labels.
Use the original saved coefficient digest to verify the hard-label
control. The other four fits are as follows.

| Fit | Hard target | Soft target | Soft source |
|---|---:|---:|---|
| N | ½ | ½ | Native probabilities |
| A | ½ | ½ | Calibration control above |
| M | ½ | ½ | Teacher with candidate-specific tilts |
| Q | 0 | 1 | Same teacher as M |

Use the original hard loss, including its handling of negative
roundoff. The soft objective per row is log Z − Σᵢ τᵢ δᵢ, where τ
denotes the soft probabilities and δ the student's listed adjustments.
This is cross entropy with a θ-independent native term removed.
The derivative with respect to a listed adjustment is the student
probability minus τᵢ. The residual term enters through normalization.
The teacher, its candidates and the histories are fixed. Verify against
a direct grouped cross entropy and finite differences on generated rows.

Use FP64 accumulation, one numerical thread, the original feature
order, zero initialization, L-BFGS-B, at most 500 iterations, ftol
10⁻¹², gtol 10⁻⁸ and the same 0.0001 L2 coefficient on every parameter,
including the intercept. Optimize the mean over all 49,152 positions
and add the penalty once. Require convergence and verify the final
objective and gradient. Bind each fit to its input receipts. Verify a
second fit before opening the 48 histories. The final greedy decision
uses the original list and unlisted maximum. Charge the original index,
all postings and all scores. This approach cannot remove F2 preparation
or convert an offline cost into measured latency.

## Matched development comparison

After admission, verify S against its original scores. Hold the 64
documents, domain order and 16,384 positions fixed. Report nats per
token, top-one counts, corrections, regressions and paired domain
effects. Report the comparable O and X measurements from the same
earlier panel. Neither O nor X supplies features to the students.
Compare the following left-minus-right loss reductions together.

| Row | Left | Right | Question |
|---:|---|---|---|
| 1 | S | M | Do soft labels help the sparse student? |
| 2 | N | M | Does it beat smoothing toward the native scores? |
| 3 | A | M | Is the ordering of the listed repeats useful? |
| 4 | S | A | Does total repeat calibration transfer? |
| 5 | S | N | Does native smoothing help by itself? |
| 6 | S | Q | Does soft supervision alone help? |
| 7 | Q | M | Does retaining the hard label help? |
| 8 | O | M | Does it outperform the earlier one-update reader? |
| 9 | M | X | How much of the gap to the teacher remains? |

Add row 10 for S minus M on distant repeats and row 11 for first
mentions, in each case divided by **all** targets. Assign recurrence
groups retrospectively with the original [full-prefix
definition](../history_profile/DESIGN.md). Verify the decomposition
across the four groups. A gain in a group cannot prove reliance on
older evidence.

Apply the [whole-document procedure](../width_trial/DESIGN.md) to all
11 effects with 20,000 stratified resamples and PCG64 seed 177313.
Recompute every interval independently. Require simultaneous lower
limits above zero on rows 1 and 2, both means at least 0.010 nats,
and no loss of total greedy hits against S before advancing M.
Separately require row 3 to gain at least 0.005 with a simultaneous
lower limit above zero to support candidate-specific distillation.
Report the older O comparison regardless. Descriptive constants cannot
clear interval checks. M is the designated student. No other row
can replace it here. This screen cannot establish an independent
gain, a new architectural mechanism or long-window behavior.
