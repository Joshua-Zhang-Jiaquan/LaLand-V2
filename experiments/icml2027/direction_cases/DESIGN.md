# Does the distant state point toward the correct token?

**Development protocol, January 1, 2027.** The [two-source comparison](../source_262/TABLES.md)
found higher loss with the longer input on both continuous sources. Its
pointer-off exchange effects were small. That comparison changes the
available addresses and input length together. This follow-up isolates the
additive background at fixed positions and separates a vocabulary shift in
the right direction from the cost of changing probabilities. The earlier
directions and source eligibility are known. Freeze the following tests
before inspecting full-vocabulary contrasts.

## Two individual cases

Reuse only the [eight precommitted training windows](../source_262/inputs.json).
Follow [the original source restrictions](../source_262/DESIGN.md) including
the verified training packets and exclusions. Freeze cycle-four F2 at
11,650 before either assigned packet, seed 42, historical CPU BF16 reader.
There are two parents from different domains, each with four disjoint
256-token targets and largely overlapping prefixes. No new examples,
unused tails, 524K standalone testing, training changes or sealed data.
Checkpoint history can include related text elsewhere.

## Three linear states

Keep 266,240 positions including targets. The intact and donor histories
differ only in positions 0 through 3,839. The last of these precedes the
first target by 262,145 positions. The next 256 common inputs protect
the flat writer with a 255-position local receptive field. The first
4,096-position chunk can still contain different writes throughout.
Only its first 3,840 **inputs** are exchanged.

- R resets the two additive accumulators just after that first chunk.
  Keep its absolute offset, writer history and page archive. Reduce the
  count passed to the decoder by 4,096. No reset of a later state.
- I carries the intact first chunk. D carries the donor version. Both
  retain their full background count.
- Retain two trained queries. Force the same ordered pair of recent exact
  pages at each block, as well as the immediately preceding page, all
  occurring after the first chunk. Verify their keys, values and chronology.
  Keep exact-page subtraction. Omit the direct pointer and every external
  overlay. This isolates sensitivity with the addresses fixed.
- Check recent writes after the first chunk and reconstruct the additive
  scan using historical FP32 boundaries. For the first window of each
  parent, check direct prefill, reset invariance across openings and an
  altered suffix label. Removing both linear paths at fixed pages must
  make predictions independent of the opening. A failed equality blocks
  the report.

The comparison I versus R includes additional mass and the influence of
the common 256-token buffer. Only I versus D changes the content of the
exchanged opening with equal count and common inputs thereafter. The
controlled states keep the original absolute positions, unlike a fresh
short crop. Cross-domain donors can create a topic or vocabulary shift.

## Exact logit decomposition

Use 64-position projection calls and the active vocabulary. For either
X = I or D, let δ be its logits minus those of R, y the target, and p
the distribution from R. Accumulate in FP64 with stable normalization.

- G(X) = log p_X(y) − log p(y), the actual loss saved.
- A(X) = δ(y) − E_p δ, the derivative of gain at zero along the line
  from the logits of R to those of X.
- K(X) = KL(p ‖ p_X), the movement cost. Check G = A − K for every term.

The second derivative is minus the variance of δ under the interpolated
distribution. If the mean A is nonpositive, a common positive interpolation
along the same logit direction cannot improve the observed average. If A
is positive but G negative, some sufficiently small positive interpolation
improves on R while the full change overshoots. This does not prescribe
scaling the internal state, which can change the direction nonlinearly.

Repeat with logits restricted and renormalized over vocabulary IDs absent
from **both** 3,840-token openings. Score only targets in that set and
assign zero to all other sites. Retain the denominator of 1,024 sites per
source. Report coverage. This conditional question excludes direct copying
of the correct ID from either opening. It does not rule out other lexical
or topical associations, local copying or tokenization effects. It is
not an unconditional language score.

## Decision and reporting

Report G, A and K for each state relative to R, plus their I minus D
differences, per source and equally averaged. Include coverage, counts,
maximal identity error and minimum observed KL, with all controls.
A favorable observation requires strictly positive G(I) and G(I) − G(D)
on **each** source. Only if the same signs hold on the conditional subset
of each source with nonzero coverage can the observation extend there.
Report alignment and overshoot separately, including mixed signs. No
threshold search, fitted blend or alternative checkpoint. No confidence
intervals, independent-trial claim, eligibility for selection, or model
promotion follows from two source records.
