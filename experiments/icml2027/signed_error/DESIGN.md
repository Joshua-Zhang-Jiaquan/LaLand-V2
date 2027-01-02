# Does remembering a prediction error help the next sparse read?

[Base distribution](../prefix_ridge/README.md) · [Linear-memory checks](../ridge_binding/README.md) · [Small student](../list_student/README.md) · [Earlier suffix observations](../history_strata/README.md)

## Question

The 40-feature linear reader failed to benefit from extra teacher
supervision. The stronger contextual reader still has substantially
lower loss. A reader can instead learn from the tokens it has just
observed. If a word was assigned high probability but failed to
appear, should the next similar query trust that word less? Separate
remembering **how often** a word was overpredicted from remembering
**when** the overprediction happened. Advancing this reader requires an advantage over a correction based
only on expected mass.

## Already observed inputs

Use the original flat F2 checkpoint at step 11,778, seed 42. Keep its
two internal reads, the S proposal and O one-update weights and the
[original E](../prefix_ridge/DESIGN.md) scoring head fixed. Reproduce
the E distribution without approximation. Keep the same ordered S
list with up to 64 postings and at most 79 distinct word IDs after
merging with the native candidates. The unlisted vocabulary retains
its conditional distribution. Do not add special access to the
current correct word or alter the reserved competitor.

Use the same 192 fitting, 48 training-validation and 64 ordinary
development histories as E. Each contains 16,128 prompt tokens and a
consecutive continuation of 256 supplied tokens. Use all positions in
each designated partition. The development panel is familiar. There is
no new training seed, checkpoint, benchmark, test split or confirmation.
Use no contextual teacher, support from a future query, remote data or
observations from other histories for the online updates.

## Online memory

Let q be E's normalized 64-dimensional pre-emission key for the current
position. It is zero when its original vector is zero. Let v be E's
current exact ridge direction computed with the committed prefix.
These two vectors come from the existing linear memory. It still
ingests the full prompt. Start the new error memory **empty** at each
continuation and read it before the next token is revealed.

For every earlier position j at which word i was on the S list, retain
a contribution from the frozen E prediction pⱼᵢ and the observation
yⱼᵢ, which equals one if that token was accepted and zero otherwise.
Define aⱼᵢ = yⱼᵢ − pⱼᵢ. Each word gets a signed sum U, a variance
scale V and a vector B. With all three initially zero, write

```
U[i] += a
V[i] += p (1 − p)
B[i] += a q
```

The signed residual is the negative derivative of log loss with
respect to an individual logit. V sums that coordinate's
diagonal curvature. A non-occurrence can therefore affect memory even
when the true word lies outside the entire list. Update exactly once per
listed ID. No unlisted ID receives an update, even if it is accepted.
The outcomes are conditional on being offered. No full-vocabulary
curvature or unbiased error estimate is assumed.

For the new query, return three signals per listed word before the write.

```
d = sqrt(1 + V[i])
r = (U[i] / d, log1p(V[i]), dot(v, B[i]) / d)
```

For an ID never offered in the continuation the three signals are
zero. No further iteration, search or query update is allowed. Keep the
error measured against E in every treatment so changing the final head
cannot change its own future inputs. The new forecast remains free
to repeat a prediction or to compensate for an overestimate.

### Controls

Use the same scoring transform on all arms. D reuses the existing
calibration inputs only. The other variants change the three
signals in the table. All learned variants start from the same E
probabilities and use the same E logit adjustments for their common
features. No arm may select among the other arms.

| Arm | Signals before the extra scoring transform | Fitted separately |
|---|---|---|
| E | Earlier exact-solve distribution without another correction | Frozen |
| D | Original posting count feature, matched suffix length and best bit agreement as in the prior calibration control | Yes |
| L | Signed U and V as above, replacing the vector signal with the latest signed error for this word, zero if missing | Yes |
| W | Expected mass only, a = −p, retaining V | Yes |
| Y | Positive observations only, a = y, retaining V | Yes |
| P | Signed U and V, with past errors shifted cyclically across the committed keys of each word | Yes |
| M | Signed U and V and the correctly paired vector B | Yes |
| A | P signals with the final M coefficients | No |

W keeps the native scale of the expected contribution but never uses
the realized outcome in the new state. Y carries actual hits in U and
B and still uses p to compute V. All methods use the causal histories
already inside E. L includes three signals and remembers the latest
error without a contextual vector. Each fitted correction has 56
parameters. E has no new parameters.

### Within-word placebo

Order the n earlier offers of word i within the current suffix. For n
positive use the previous key in that sequence, wrapping at the first
offer. The shifted vector is

```
Bshift = a₁ qₙ + sum from j=2 to n of aⱼ qⱼ₋₁ .
```

This is zero with no offers. With one offer it is identical to B.
Each subsequent write uses only a previously stored first error and
last key for the same word.

```
Bshift += a_new q_last + a_first (q_new − q_last)
```

The multiset of keys, the multiset of errors, the scalar sums and all
feedback about earlier opportunities stay fixed at each read. Only
their pairing changes. The shift can alter recency associations even
within a word. It cannot identify a semantic interpretation by itself.
P tests against fitting this alternate representation. A tests the
same change without retraining the readout.

## Fitting and verification

Apply [the existing transform](../prefix_ridge/scoring.py) on E.
Take the outer product of the seven components (one, three transformed
signals and their squares, using inverse hyperbolic sine) with the
eight fixed common components. The last common component is E's
cumulative listed adjustment divided by 12. Use E's residual and
listed probabilities as the base. Use the same bounded change
4 tanh(xᵀθ / 4), complete normalization, reserved greedy competitor
and fitting objective with L2 coefficient 0.0001 on all 56 parameters.
Store features in FP32 and form accumulated signals, loss, gradient
and optimization steps in FP64. Use one numerical thread. Fit
D, L, W, Y, P and M in that order. Use the original zero initialization
and L-BFGS-B settings, including its 500 iteration ceiling. Record
the design ranks. Verify convergence, the final objective, gradient
and a second independent fit before using validation.

1. Require prefix isolation and generated comparisons with a direct
   chronological reference. Include no offers, a repeated offer,
   a false positive followed by a hit, a correct target outside the
   list, zero keys and extreme probabilities. Verify the placebo
   recursion against explicit within-word shifts and check the
   signed decomposition B = Bpositive + Bexpected as well as U.
2. Validate the aligned E probabilities, list and labels on the
   original records. Require the same signals as a direct calculation
   to absolute tolerance 10⁻¹⁰, with exact integer state. Verify that
   future observations cannot change earlier features, losses for
   the same possible target or greedy IDs. Use seven edits on the
   first development history and at least one on every other history.
   For an edit at a prediction, compare through that prediction.
   Reuse the [earlier edit convention](../ridge_binding/DESIGN.md).
3. Check the first position has all-zero new memory. Require B and
   Bshift to agree with one prior offer. Require the alternate and
   aligned read at fixed M weights to match on every row where no
   word on the list yet has two earlier offers. The common features
   may change the first prediction even with an empty memory.
4. Freeze the six fitted arms, reproduce the 48-history training
   validation twice, then admit development. Verify the earlier E
   losses and indicators, all 16,384 ordered labels, group counts,
   positive normalization, log losses, greedy changes and any clipping.
   Independently replay all 64 histories and repeat the full reduction.

## Paired decisions

Use nats per prediction, positive when the right-hand arm has lower
loss. Average all 256 predictions within each of the 64 histories.
Keep all 11 contrasts together for inference.

| Row | Left minus right | Interpretation |
|---:|---|---|
| 1 | E − M | Extra correction |
| 2 | D − M | Extra parameters and recalibration |
| 3 | L − M | Error in context versus scalar information |
| 4 | W − M | Value of including past outcomes |
| 5 | Y − M | Value of subtracting expectations |
| 6 | P − M | Error and key pairing after refitting |
| 7 | A − M | Error and key pairing with fixed coefficients |
| 8 | E − L | Scalar benefit without the contextual vector |
| 9 | E − W | Expected mass benefit |
| 10 | E − Y | Positive write benefit |
| 11 | E − D | Pure calibration benefit |

Resample 16 histories per domain with replacement, remaining paired
across arms. Use 20,000 common draws with PCG64 seed 177313 and the
[whole-history procedure](../width_trial/DESIGN.md). Use the 95th
percentile of the largest absolute standardized centered deviation
across nonconstant effects for simultaneous intervals. Compute all
intervals independently a second way. Constants are descriptive.
Report domain losses and hits, corrections, regressions and the four
[previous-occurrence contributions](../history_profile/DESIGN.md)
after scoring. Also report how many proposed entries and rows had
at least two prior offers to allow a nontrivial shift. Never choose a
subgroup for the decision.

- **Practical gain.** Require each of rows 1–3 to reach 0.010 nats
  with a strictly positive simultaneous lower limit and M to retain
  at least E's total number of correct predictions.
- **Signed information.** Require positive simultaneous lower limits
  on rows 4 and 5.
- **Pairing.** Require positive simultaneous lower limits on rows 6
  and 7 and row 6 to reach 0.005 nats.
- **Decision.** Advance M to a separate cost trial only if all three
  requirements pass. If the simultaneous upper limit of nonconstant
  row 3 is below 0.010, the data exclude the targeted size of the
  additional gain over L for this intervention on this panel. Other
  contrasts cannot rescue the decision.

### Cost and interpretation

With d = 64, the logical extra FP64 state of M is 528 bytes per
active word, plus the map from vocabulary IDs to slots. It requires
at most 79 vector reads and writes per position, with no separate
prompt residual pass. The cyclic control needs additional bookkeeping.
Report map costs and observed active words. Charge the E reader,
the new memory and scoring head if a timing trial is admitted.
No claim follows about end-to-end speed or output quality outside
the panel.

Every new update comes from the **current 256-token continuation**.
An improvement could be online adaptation to recent errors, even on
words seen much earlier in the model input. It cannot establish
precise recall across 262K, an independent replication or a reason to
scale the model.
