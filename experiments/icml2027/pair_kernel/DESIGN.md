# Does page similarity transfer across token names and slot changes?

The [preceding synthetic comparison](../pair_probability/TABLES.md)
measured 0.0300 nats on the original four-record layouts with aligned
ID-pair weights. Moving the two values to different slots or changing their
IDs raised loss above 0.85. The complete cross table reached 0.4063 on
split offsets but 1.1302 with distractors. Those results motivated this
development hypothesis. Can a single symmetric page statistic recover
useful 96-way likelihood on all three challenges?

## One frozen input and fitting schedule

Use [the public panels and fitting order](../pair_probability/DESIGN.md)
and pin [their aggregate](../pair_probability/result.json) to SHA-256
`537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8`.
The historical lexical oracle in [pair_access](../pair_access/lookup.py)
scans only the visible prefix. It chooses two earlier pages using the
last visible page as query. Check the returned addresses for visibility.
The scorer receives only the selected contents and missing-page masks.
Expected locations are used solely to report retrieval hits. Keep misses.
The selector already matched the native implementation on the reused
panels. The additional cases use the oracle only.

Fit each of nine independent heads from zero on 192 training quartets in
order. Each sees exactly 768 rows once. Use FP64, an independent intercept
per vocabulary ID and SGD with learning rate four on the mean 96-way cross
entropy in each quartet. No changes to initial weights, tuning, early
selection or refitting. Reproduce the four earlier heads, their final
parameter hashes, visits and all reused scores. Stop on mismatch.

## New scalar heads

For histograms a and b of the two 16-token pages define the number C of
cross-page collisions as the dot product of a and b. Define W as the sum
over both pages of the number of unordered equal pairs within each page.
Use one scalar per head with 96 learned slopes and 96 intercepts.

| Head | Scalar |
|---|---|
| Centered, primary | (C − W) / 4 |
| Raw collisions | C / 4 |
| Within only | −W / 4 |
| Pooled roles | (C + W) / (31 × 4) |
| Null | 0 |

Compute C and W even in the null. Missing either page sets all scalars to
zero. The common divisor is the square root of the page size. The centered
numerator equals 16 minus half the squared histogram distance. Equal counts
added to both pages cancel in the distance. In a uniform reassignment of
the 32 tokens to two balanced pages each colliding pair has probability
16/31 of crossing. Pooled roles therefore averages the signed statistic
over all such reassignments. It retains total collision information.
Only the null removes all input signal. No input token class, absolute or
relative position, fitted ID table or answer-dependent feature enters these
five heads. Comparing token identities is an inductive bias tailored to a
relation task. No direct extraction of designated operands is permitted.

Check the distance identity, page swaps, independent slot permutations and a
vocabulary bijection on every row. Record per-forward input visits, distinct
histogram bins and nonzero scalar counts. Each feature could be computed
in one pass with storage bounded by 32 distinct IDs. Include fit sizes and
the earlier heads' different work. No speed claim follows from these counts.

## Reused and new development panels

Keep every earlier panel. In addition generate 12 independent layouts with
the exact same algorithm and the new namespace `pair-kernel-v1/42/{i}` for
i from 0 through 11. Repeat fresh, common, split, unseen and distractors on
each layout. Check generator parity with the previous namespace. Check no
reused fresh archive or query. No example from these panels may fit a head.

Require identical ordered retrieval, collision statistics and scalar-head
logits for fresh, common, split and unseen within each namespace. They
measure one structural invariance, never four independent trials. Check
distractor retrieval separately. On the same selected pages audit additions
and removals by token multiplicity. Where the added multisets match, verify
that the change in the signed histogram difference is entirely determined
by the removed tokens. Report how often the vector and its squared norm
change. Replacing unrelated filler tokens can change both despite equal
additions. Record any changed selection or unmatched additions separately.

## Outcomes fixed before running

Report all 96-way NLLs, geometric probabilities, top-one counts, strict
target margins against the other answer, near ties at 1e-12, whole groups
and paired comparator minus centered NLL. Average over each whole quartet
or layout, then count signs at absolute tolerance 1e-12. Positive favors
centered. The same layouts support the paired comparisons.

The primary transfer screen uses split, unseen and distractors on the 12
new layouts. Each panel must have strictly lower centered NLL than both
null and additive and strictly more than half of the rows with a positive
target margin. Any failure rules out joint recovery on the new cases.
Report the identical rule for the reused layouts. A recovery claim across
both namespaces requires both screens to pass. Separately report whether
centered beats both aligned and cross in NLL on each challenge, and whether
it beats pooled roles. These diagnostics cannot rescue a failed screen.

These are descriptive criteria on small generated samples. The new draws
share the task generator with development data. The fresh, split and unseen
views of one layout share its archive background. No confidence claim,
neural intervention, language benchmark, scaling decision or training
credit follows. Report failures and clean-template tradeoffs.
