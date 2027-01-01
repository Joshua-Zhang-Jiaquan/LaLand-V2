# Does tracking a specific earlier passage improve causal prediction?

**Locked on January 1, 2027 before running this predictor.** The already observed interim [short reader](../short_reader_262/DESIGN.md) improved against the native 262K neural reader. Extending the extra index from 4K to 262K improved only three of 20 pairs. A long match can predict the next token well for several steps. Reassigning that confidence to a different passage after a mismatch can be costly. Here we retain evidence for up to four particular source positions across predictions.

This is development work. The primary readout is the [final F2 panel at 11,778](../short_endpoint/DESIGN.md) after 10B positions. The 11,650 replay is exploratory. Both use the same 40 familiar packed rows, adjacent reciprocal pairs within each language, the same 256 targets and seed 42. Results at different lengths and weights do not constitute independent repetitions. Require exact prior short-reader replay at each step, including gate receipts, before analysis. Use only the existing local neural scores and accepted tokens. No neural call, new document, training change, independent 524K job or sealed access.

## A predictive state over four successors

Let B be the existing causal posterior of the native 4K neural reader and its local continuation index. The local history starts 4,096 positions from the end of the recipient including its targets. It stays fixed for all policies. Recover its postings from the single [four-key index](../suffix_cache/index.py) by [cropping](../dual_history/__init__.py) and reranking. Resolve ties by equal mass per posting. Collapse duplicates only when evaluating token probabilities. All positions below are absolute in the 262,144 or 524,288 array. All lookups precede observing the target.

W contains the longest matches among the four most recent postings for the last four visible IDs in the chosen scope. Extend matches left by at most 16 tokens in total, respecting each crop. For each successor p in W let x[p] be the earlier successor token. Use a = 1/32 and b = 15/16 throughout, tied to block length and match limit. Start every recipient with an empty state z. For a nonempty W set

    v[p] = a / |W| + (b − a) z[p−1]
    A(y) = (1 − sum(v)) B(y) + sum(v[p] for p with x[p] = y).

A missing predecessor has zero mass. After observing y set z[p] = v[p] / A(y) if x[p] = y and zero otherwise. Discard all other entries. With no match use A = B and empty z. A token can be observed in several earlier positions. Keep their separate credit. A predecessor moves one step only when the next successor ranks among the current winners. This uses at most four persistent position weights and retains no attention matrix. It leaves the model's trained pointer and linear attention untouched.

The sum of z is at most one by normalization. Each prediction assigns at least 1−b of its mass to B. The deployed comparison uses the equal mixture **over sequences** of B and A with a causal posterior update at each target. Reset only at the start of a recipient. Loss in excess of B is at most log(2) nats at every prefix in exact arithmetic. This gives no bound for an arbitrary interior interval. Apply the same outer mixture to every new control.

## Controls and decisions

Keep the original [scopes and treatment](../short_endpoint/DESIGN.md) at each checkpoint. Buffer keeps 131,328 or 266,240 tokens respectively. The exchanged history replaces the older prefix with the partner's while leaving B untouched. Positive gains are control NLL minus the full, position-tracking predictor NLL. Report all seven in this order.

1. Local posterior B.
2. Original full-index posterior on the short neural view.
3. Same treatment, restricted to winners of the local index.
4. Same full treatment with z always zero.
5. Same full treatment with a single unkeyed continuation state. Allocate a + (b − a) sum(z) uniformly over current winners. This transfers credit across addresses.
6. Same treatment with the buffered index.
7. Same treatment with exchanged history.

Resample 10 whole reciprocal pairs per language with replacement in 10,000 common draws, NumPy PCG64 seed 42. Compute per-contrast percentile 95% intervals and a simultaneous band from the 95th percentile of the maximum absolute centered error across the seven contrasts. A gain over the existing local and full policies requires positive lower simultaneous bounds for 1 and 2. Evidence for tracking source identity requires 4 and 5. Evidence for distant entries requires 3, 6 and 7. A joint advantage requires all seven. Use the mean over all targets for these decisions. Report languages, first versus later positions, signs and removal of the three largest positive pair contributions. Use a 10⁻¹² nats per target tolerance for ties only. No control may be dropped after inspection.

Check the causal likelihood against independent unnormalized sequence mass propagation. Verify exact prefix order and normalized mass, ties on the same ID, position reassignment, abstention, interrupted copying and prefix loss bounds. Report how often the keyed and unkeyed recurrences actually differ, how often a successor inherits mass, and how often a carried remote position predicts correctly. This comparison concerns predictive likelihood and direct copying. It cannot show that the learned state represents a distant fact, that the model can reason across documents or that the procedure scales to production.
