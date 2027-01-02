# Can the reader learn which part of its prefix to trust?

[Earlier pooled and adaptive controls](../vote_state/README.md) · [Allocation](../remote_abstain/shares.py)

The calibrated reader assigns probability to continuations seen after
a matching sequence of words. Occasionally an answer comes from an
older part of the input. The previous online rule updated its trust in
the whole opening or in two match types. Its comparison with one pooled
weight was inconclusive on the packed 524K histories. This study asks
whether a small state **for each contiguous region** can improve on
both pooled trust and an equally large state with interleaved membership.

## Fixed inputs

Reconstruct the earlier [two panels](../vote_state/DESIGN.md)
including every recipient, reciprocal partner, suffix and posting.
Require byte-for-byte reproduction of both earlier aggregate records.

| Development panel | Width | Opening | Retained | Regions | Recipients | Minimum lag |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 16,384 | 12,288 | 4,096 | 3 | 240 | 3,841 |
| Packed | 524,288 | 258,048 | 266,240 | 63 | 40 | 265,985 |

Original F2 at step 11,778 with seed 42 supplies native probabilities
from the same 4K window. Score the final 256 supplied words in each
history. The earliest possible prediction has zero-based index
width − 256. A selected continuation at index s is distant if and only
if s is inside the opening. This rule uses the index of the proposed
word, even when a matching key straddles a boundary. In a second view
replace only the opening with the original reciprocal partner's
opening. Rebuild all state independently in both views. The recent-only
lookup is the original comparator with the opening removed.

Use no fitting, threshold selection, new checkpoint, additional
neural scoring or independent test data. These are already examined
development histories. The packed inputs combine multiple texts.
Any positive result here would concern the lookup memory on these
inputs. It could not establish comprehension of a continuous 524K
document or attribute an effect to a second neural query.

## One read and a posterior update

Start from the intact calibrated forecast at each position. It provides
the native coefficient b and a finite set of votes with positions s,
words w and masses m which sum to 1 − b. Keep every local mass.
For each distant vote retain fraction r_g, the current probability
that its group g is useful. Return the remaining mass to the native
distribution. The sparse law for a proposed word y with native
probability p(y) is

```
p*(y) = b p(y) + sum_local m I[w=y]
        + sum_distant m ((1-r_g) p(y) + r_g I[w=y]).
```

Compute all mass before observing the accepted word. Update the same
intact calibration process as the parent, independently of the new
estimates. Reset all trust probabilities to one half at the beginning
of the scored suffix and keep them across internal model blocks.
Use no extra query. Use the following fixed partitions.

| Name | Index of a vote at position s | State size |
|---|---|---:|
| region | floor(s / 4,096) | B |
| stripe | s modulo B | B |
| pool | 0 | 1 |

B is the opening length divided by 4,096. Each group under region and
stripe contains exactly 4,096 positions. They can receive different
numbers of selected votes and updates. Stripe preserves capacity and
size but breaks local continuity. Reselecting candidates, reweighting
local votes, using a future match or using the label in the forecast
is forbidden.

For each active group g form L₁ and L₀ for the accepted word by setting
just r_g to 1 and 0 respectively. All other groups retain their values
from **before** the update. The next log odds equal the old log odds
plus log L₁ − log L₀. Update all active groups simultaneously. A group
is active if any selected vote is assigned to it. A zero-mass vote
alone has no effect. Unselected groups keep their odds.

Under a product prior on binary usefulness variables, the conditional
likelihood is linear in each variable. Integrating the other variables
therefore amounts to inserting their current means. Bayes' rule gives
the individual posterior odds above. The update discards posterior
correlations before the next prediction. It is exact for the pooled
variable and generally approximate for the other two partitions.
There is no multi-group sequence regret guarantee. The persistent
state is B numbers and a step counter. The implementation may do
additional arithmetic on the current list. Report work counts instead
of claiming a latency improvement.

## Verification

Rebuild the sparse law from individual shares. Check every active
rate, all named probabilities, the native coefficient and the loss.
Use independent higher-precision products for the two marginal
weights in each group. Verify the normalized states after updating
using the original, shared pre-observation weights. Require pool to
match the earlier pooled trajectory at every position and check the
invariant forecasts on the intact and exchanged views. Use an absolute
tolerance of 2 × 10⁻¹⁰. Require generated checks that permuting
occurrences does not introduce a sequential update, that local shares
are retained and that the current accepted word cannot affect the
current forecast. Reproduce the complete aggregate twice. Only
publish case-free measurements.

Count positions with any distant vote, multiple active groups and at
least one previously active group. Also report the total number of
distant votes, group updates and mean pre-observation retention over
active groups. Report both opening views. These are descriptive
diagnostics. No measurement may define a subgroup for the decision.

## Paired decisions

Average over **all** 256 targets per recipient. Use ten contrasts
of negative log likelihood per token in nats. Take the following
comparators minus region in order, then add the exchanged comparison.

1. Pooled trust
2. Interleaved groups (stripe)
3. Previous adaptive rule (safe)
4. Fixed one half
5. Return all distant shares
6. Keep all distant shares
7. Recent lookup
8. Exchanged opening with region updates
9. Native
10. Exchanged pooled minus exchanged region

Keep reciprocal recipients together. Apply the earlier stratified
whole-pair procedure to all ten effects jointly. Use 10,000 common
draws with PCG64 seed 42, sampling 30 pairs within each of four domains
on ordinary inputs and 10 pairs within each of two domains on packed
inputs. Allocate the error rate across the two panels by constructing
a 97.5% simultaneous band within each. A constant column cannot pass.
Verify both count-based and direct-index draws.

- **Location.** Require a positive simultaneous lower limit against
  both pooled and stripe and a mean advantage of at least 0.002 nats
  against pooled on that panel.
- **Distance.** Require a positive simultaneous lower limit for each of
  recent minus region and exchanged region minus region. Both means
  must remain positive after dropping up to their three most favorable
  positive reciprocal pairs separately as in the earlier study.

The designated candidate is region. Decide each panel separately
with unrounded values. The two decisions answer different questions.
Only a packed distance pass would support additional evidence beyond
262,144 on this test, and only a joint packed pass would support the
proposed location mechanism at that distance. A failed decision cannot
be rescued by another variant or a subset.
