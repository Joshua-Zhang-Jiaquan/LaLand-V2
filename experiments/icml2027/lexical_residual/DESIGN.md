# Can the prompt codes improve a fixed lexical candidate list?

[Prompt substitution](../prompt_codes/README.md) · [Lexical proposal](../sketch_local/README.md) · [Loss](../sketch_law/__init__.py) · [Earlier head fits](../sketch_fit/README.md)

The inferred prompt keys predicted more of the teacher bits when using
several lags, but direct substitution lost 0.059156 nats to GL. That
experiment changed the local proposals. Here **every new reader sees
exactly the same candidates as GL**. We test whether the bit agreement
can help rescore those candidates. The correction can vanish completely.
A failed comparison closes this form of prompt-key reuse.

## Inputs and split

Use original two-query F2 at step 11,778, seed 42, and the existing
192 fitting and 48 training-validation traces. On the development
side use the same 64 familiar histories, suffix positions, four domains,
lexical postings and three comparison records from the
[earlier experiment](../prompt_codes/result.json). Preserve the
16,128-word prompt and predict the following 256 words, one at a
time, with supplied words committed after scoring.

The **training-side** traces used 16K neural context. The **development**
traces were separately produced with 4K neural context and the same
16K lexical history. Only the last 256 neural states are projected
for this new policy. Training tests whether the fitted adjustment
transfers across this change. Cropping a dictionary does not reproduce
the short neural capture. No new model inference is allowed.

Use the same frozen 64-bit projection, the earlier token tables fit
only to the 192 fitting prompts, and the original full-data lexical
coefficients for validation and development. The two extra lexical
fits below use only training histories. Do not choose epochs, splits,
hyperparameters or features on training validation or development.
Reproducing previous results on these histories does not constitute
independent evidence.

## Features with the list held fixed

At each step, build GL from the 16K lexical index using its 32 lexical
posting slots and original native candidate rule. Preserve order,
unlisted mass, resolved duplicates and reserved rank 16. The candidate
log probabilities and vocabulary visibility have the same source as GL.
Use only postings in absolute positions 12,288 through 16,127 inclusive
for the new features. This is the 3,840-token local prompt. Drop
postings offering the reserved ID. Count each posted **position** at
most once within that prediction. A word with several distinct positions
can contribute several agreements. Positions in the continuation
remain available in GL but never enter the added features.

Build the three-stage PS prompt codes starting with empty history at
position 12,288. The code for an address uses earlier tokens only.
Each active query uses the projected pre-emission state. The aligned
agreement at an eligible position is

```
a = 1 − popcount(prompt_code XOR query_code) / 32.
```

For each word define n as the number of its eligible positions,
m as the mean agreement and b as the maximum, which can be negative.
Read u, s and r from GL's stored surprise, suffix and recency features.
Use those FP32 values promoted to FP64 for interactions. When n is
zero, set all six entries to zero in **every** arm. Otherwise use

| Arm | Features | Fit |
|---|---|---|
| A | 1, m, b, b·u, b·s, b·r | Aligned |
| B | As A after cyclic left rotation of the prompt bits by 16 | Rotated |
| F | Same rotated features as B | Reuse the A coefficients |
| C | 1, log₂(1+n)/6, u, s, r, s·u | Lexical only |

B and C have the same number of coefficients, masks, candidate lists
and fitting procedure as A. B keeps the relationships between prompt
codes but changes alignment to the active query. The GL reference
uses no adjustment. Keep prior GS with neural prompt states and PS
with inferred prompt states as additional references only.

## Fitting and causal checks

Add a single six-coefficient dot product to the original unbounded
linear GL score **before** applying the original bound, 12 tanh(score/12). Use the unchanged normalization and exact
greedy tie rule. Require zero coefficients to reproduce every
probability, log normalizer and discrete decision on each GL batch.
Compute the unbounded offsets using the original per-history blocks.

Fit two additional lexical heads from the archived GL training lists,
one on each parity of the zero-based indices 0 through 191. Generate
the raw GL offsets for each fitting history with the opposite parity
head. No suffix label can train the lexical head supplying that
history's offset. The prompt tables and projection are shared and
were fit without the continuation labels.

Fit A, B and C independently on all 192 histories using those offsets.
For the two 40-coefficient lexical fits and three six-coefficient
corrections use zero initial coefficients and L-BFGS-B on mean
per-target negative log likelihood plus 0.00005 times the squared
coefficient norm. Stop at the existing tolerances of 10⁻¹² for
function decrease and 10⁻⁸ for gradient, at most 500 iterations.
Require optimizer success, finite values and an independently
recomputed objective and gradient. Repeat fits, freeze all
coefficients, then record the 48 training-validation histories
before replaying development. Keep numerical clipping counts.

Require identical GL proposals, targets, control scores and ordered
histories to the earlier runs. Check every correction against an
independent scalar reconstruction of the features. On the first
development history change the accepted ID and future observations
at positions 0, 1, 31, 32, 125, 254 and 255 separately. Include one
edit per other history cycling through those positions. Verify
features and decisions through each edited prediction and all
earlier observed losses. Require exact discrete values, maximum
feature difference 10⁻¹² and maximum forecast and loss difference
10⁻¹¹. Repeat every comparison and reduction. A mismatch invalidates
the result.

## Prespecified decision

Use the same paired development procedure as the earlier prompt
study. Compute loss differences in nats, left minus right, on the
last 256 targets in every history. Draw 20,000 samples of 16 histories
per domain with replacement using PCG64 seed 177313. Simultaneous
95% intervals use the largest absolute standardized centered deviation
across the eight differences. Check using resampling counts. Constant
effects are descriptive. Report hit changes, domain means and the
four previous-occurrence groups after all predictions are fixed.

| Row | Loss contrast | Test |
|---:|---|---|
| 1 | GL − A | Gain ≥ 0.010, positive lower limit and A hits ≥ GL hits |
| 2 | C − A | Gain ≥ 0.005 and positive lower limit |
| 3 | B − A | Gain ≥ 0.005 and positive lower limit |
| 4 | F − A | Positive lower limit |
| 5 | GS − A | Nonconstant lower limit strictly above −0.020 |
| 6 | PS − A | Diagnostic comparison with the earlier substitution |
| 7 | GL − C | Diagnostic change from lexical recalibration |
| 8 | GL − B | Diagnostic change under rotated alignment |

All five tests must pass before a timing trial. A nonconstant first
contrast with upper limit below 0.010 excludes the target size on
this panel for this adjustment. Do not promote a diagnostic winner.

A requires the earlier shared 2,069,004-byte tables, 30,720 prompt
code bytes, an active projection, six FP64 coefficients and at most
32 agreement calculations per position. The projection, lexical
lookup and temporary buffers are additional costs. No speed or
distant-memory claim follows from this evaluation. All additional
agreement signals come from within the last 4K positions.
