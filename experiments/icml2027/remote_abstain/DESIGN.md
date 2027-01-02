# Would a remote vote help more than returning its share to F2?

## Motivation and scope

Freeze this exploratory follow-up before measuring the six comparisons. We
know the initial [remote-value result](../remote_value/DESIGN.md). Rotation
hurt on the short gate, but it also changed the distinct-word interpolation
weights at 396 sites. The combined and recent comparisons were unresolved.
An unrelated word could be worse than either the intact forecast or simply
giving its probability mass back to the native distribution. Test both
alternatives under exactly the same pre-observation state and allocation of
votes. Do not fit a parameter, select a subset, change the earlier decision,
run a model, admit a checkpoint or open any new cases.

Use source `54a457c` and require the independently verified parent result
at `remote_value/result.json`, SHA-256
`d7900eaf359cb9852b17acb4992ae0035baeda93d4a74827def2a72a30137704`.
Require byte-identical parent replay through its existing verified chain.
Observe the original verified lists, losses, state and decisions through
private copies of the same functions. Preserve every parent view. Do not
publish observations if any identity, cohort or numerical check fails.

Use F2 at step 11,778, 10 billion training positions, seed 42. Keep all 40
packed development histories in original order, ten adjacent reciprocal
pairs within English then ten within Chinese. Each recipient supplies 256
targets beginning at position 524,032. All comparisons use the identical
4K neural likelihood with its original trained pointer and the unmodified
lookup on the accepted prefix. The opening is [0, 258048). Both original
and substituted remote positions precede every target by at least 265,985
positions. Crossing matches whose successor is outside the opening keep
their original values and shares.

## Allocation before observing the token

On an exact four-ID hit retain every longest tie among the original postings
and assign one equal vote per occurrence. Otherwise take the original one-,
two- and three-ID lists in increasing order. Ignore empty lists. The first
occupied list gives its n occurrences equal shares of 1/n. For each later
occupied list let n be its number of occurrences and d the number of
distinct original successor words on that list. Multiply all previous
occurrence shares by d/(n+d) and give each new occurrence 1/(n+d). Keep
duplicate positions and words as separate contributions even across lists.
Do all of this before changing any word.

Multiply every share by the intact forecast's sparse fraction from the
active gate's calibrated prior over 0, 1/32, 1/2 and 15/16. Sum duplicate
word masses only after the intervention. Let B be the native distribution,
b the original neural coefficient, L and R the mass functions from local
and remote occurrences, and r the total mass of R. Form three distributions.

* Intact uses bB + L + R.
* Abstain uses (b+r)B + L. Keep each local share unchanged. Do not reopen
  a gate or redistribute the returned mass over the remaining postings.
* Rotate uses bB + L + R'. A remote occurrence at p now votes for the word
  at (p + 129024) mod 258048 with its original share. Do not regroup,
  re-query or recompute interpolation weights from the changed words.

Hold the gate, position, length, order, tie resolution and full accepted
prefix fixed. With no winning remote vote all predictions agree exactly.
Read the observed token and neural loss for scoring only. Advance only
the original intact state after scoring. Carry that state across block
boundaries and reset once per recipient. Never feed counterfactual
likelihoods into that state.

## Fixed family and decision

In each case take control loss minus intact loss in nats per target. A
positive value favors intact. The order in the one simultaneous family is

1. Short abstain
2. Short fixed-share rotation
3. Exact abstain
4. Exact fixed-share rotation
5. Both abstain
6. Both fixed-share rotation

An individual gate intervention equals intact off its gate. Both applies
the requested intervention on whichever gate is active. Use all 10,240
targets in every mean including positions without votes, without remote
access or without a change. Average the two 256-position recipients in
each pair. Weight all twenty pairs equally.

Reuse the [parent resampling rule](../remote_value/stats.py) at width six.
Draw 10,000 shared paired bootstrap replicates with replacement, ten pairs
within each language, NumPy PCG64 seed 42 in English then Chinese order.
Use the linear 95th percentile of the maximum absolute centered deviation
divided by each fixed bootstrap SD (ddof 1). Construct simultaneous
two-sided bands. Set scale to zero for constants within both languages
or SD at most 1e-15. Omit these effects from the maximum and give point
bands without a directional decision. An empty maximum is zero.

Immediate marginal utility on **Short** requires strictly positive
unrounded lower simultaneous limits with positive scale for **both**
Short comparisons. A strictly negative upper limit with positive scale
is a loss. Other comparisons are unresolved unless their own bands clear
zero. Exact and Both are secondary. Keep the earlier recent result in its
original study. It has no role in this six-effect family. Do not infer
end-to-end deployment utility, learned neural reach, compact-key quality,
independent generalization, long-document reasoning or a serving speedup.

## Verification and descriptive statistics

* Independently reconstruct FP64 distributions and target probabilities.
  Verify nonnegative normalized mass, local and remote conservation, intact
  score and support parity, and the identity that abstention changes the
  accepted probability by r times native probability minus the remote
  target mass. Permit absolute errors at most 2e-10. Confirm unchanged
  forecasts on no-ops. Preserve the exact parent rotation for Exact.
  Fixed-share rotation must agree with parent rotation wherever distinct
  counts cannot change interpolation, up to the same numerical tolerance.
* Verify Both minus Exact minus Short gains are zero per target for each
  intervention and in each domain mean. Report the largest discrepancy.
  Keep the original eligibility, active and selected-remote counts. Check
  prefix isolation, ties, repeated IDs, crossing records, and independent
  sparse mass and state carry on generated examples.
* Report levels and gains overall and by language, marginal percentile
  intervals, signs of the 20 paired effects (tolerance 1e-12), median and
  the remaining mean after removing up to three largest positive pairs
  above tolerance. Report target support transitions relative to intact.
  Contributions always use all targets as denominator.
* For each gate and Both report remote probability mass per target and
  per eligible position, remote share on the accepted word, and mean mass
  by key length (one through three on Short, exact as one channel).
  Partition abstention gains and losses by whether a remote or local vote
  supports the accepted token, allowing overlap. Report counts and signed
  contributions including the cost of incorrect remote votes. On a remote
  miss abstention cannot raise loss beyond rounding. Show contributions
  on the earlier short interpolation changes. These decompositions and all
  conditional quantities are descriptive and cannot change the decision.

Keep all row-level data and private trajectories outside the repository.
Release only verified aggregate counts, measurements and commitments.
