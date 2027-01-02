# Can one prompt-selected page recover the value of 23?

## Condition for opening this comparison

This plan fixes an alternative to the anonymous [page posterior](../interrupted/DESIGN.md)
before viewing its development results. Run on real development histories
only if the parent passes its complete advance rule in **both** splits.
Require the replayed parent and an external aggregate SHA-256 to agree.
If that condition fails, keep this implementation as a generated-data
test and record the decision. No search over alternative control definitions,
page priors, tie breakers or thresholds.

## Matched positions and controls

Use the same 240 ordinary F2 histories at step 11,778, the same frozen
neural 4K suffix forecasts, the same 120 reciprocal pairs and the same
two half-domain donor assignments. The reader knows which segment is
recent. All 23 earlier openings have the same role. Evaluation labels
identify the distant page only for checking and intervening. The same
32-token overlap audit runs after prediction. Never select or exclude
any history using a score or overlap result.

Each opening is 12,288 tokens. There are 22 additional openings between
the aligned one and the recent buffer. The first scored token is at
286,464 and the minimum distance to the aligned opening is 274,177.
The task concerns recovery of lexical predictions across a constructed
interruption. It cannot establish the native neural context length or
behavior on a continuous natural text.

## Choose once from the prompt

Before the first of the 256 scored tokens, turn the **3,840 accepted
recent prompt IDs** into a set. For each ID seen in one or more openings,
let d be the number of pages containing it. Assign the integer weight

```
w = floor(2^20 × (23 − d) / d).
```

This is a fixed inverse-frequency weighting. A ubiquitous token has zero
weight. Repeated tokens count only once. For page j let I be the sum of
weights on IDs common to j and the prompt, and D the sum of weights on j.
Compare I²/D with integer cross-products. Treat zero D as zero score.
This is the ranking of the squared weighted cosine because the prompt
normalizer is common. Select a page only for a unique positive maximum.
On a tie or complete miss, use the calibrated recent reader. Neither
ordered position nor the assigned opening's identity breaks a tie.
Never reroute after reading suffix tokens.

Build a uint32 inverted mask for each of 248,070 IDs. One bit per earlier
page indicates presence. Query at most 3,840 distinct masks once for the
whole suffix. Test agreement with an independent set-based calculation
and invariance under joint relabeling of the pages. The real comparison
charges both the primary and flat normalizers even though the primary
needs only its own.

## Forecast and matched perturbations

Calibrate the recent reader and one reader with the selected opening
and recent buffer under the original posting rules. Combine their laws
with prior 1/2 each. Update this two-way posterior after each accepted
token and never reveal the assigned page. Each specialist also updates
its own two copy-rate posteriors. Prefix regret is bounded by log 2
against either of these two specialists. This does **not** bound the
loss against the unselected aligned page.

| Comparator | Intervention |
|---|---|
| recent | Calibrated recent reader alone |
| removed | Remove the aligned opening, keep 23 slots and rebuild the synopsis with this slot empty |
| exchange | Insert the reciprocal opening in that slot and rebuild before selecting |
| rotate | Shift only aligned successor values by 6,144 modulo 12,288, keeping the same keys and choice |
| wrong | After selecting j, read page (j + 11) mod 23. Preserve abstentions |
| flat | Use unit weight even on ubiquitous IDs and select by plain binary cosine |
| selected | Always trust the chosen calibrated specialist on non-abstentions |
| fixed | Keep the outer mixture at 1/2 while both specialists adapt internally |
| posterior | Earlier adaptive mixture of all 23 experts and recent |
| global | Earlier single calibration over the most recent postings across all pages |
| alone | Earlier calibrated reader with the correct opening supplied |
| native | Frozen neural forecast |

The displaced-page control keeps the selection work. Its results can
reflect recency or topical differences between pages. Removal, exchange
and rotation separate address, information and value effects. Flat
changes only relative weighting. Report how often each selector chooses
the assigned page, abstains or chooses a filler. Do not confer a pass on
the basis of address accuracy.

## Evidence rule

Keep the earlier donor-conditioned inference. Average over 256 suffix
tokens and the two directions of a pair. In each split of 15 pairs per
domain, sample paired rows within domain 10,000 times using PCG64 seed
42. Joint intervals use the 97.5th percentile of the maximum absolute
standardized centered deviation over all 12 paired contrasts in that
split. Both splits must pass. They reuse the donor banks in opposite
roles. Pooled means, pointwise intervals and overlap sensitivity do not
determine any decisions.

Positive means comparator NLL minus prompt NLL. A robust gain requires
nonzero scale, positive joint lower limit and positive trimmed mean after
removing up to three strongest positive pair differences in each split.

1. Distance requires robust gains over recent, removed and exchange.
2. Binding also requires robust gains over rotate and wrong.
3. Retention requires nonzero scale with both joint lower and trimmed
   gain above −0.005 nats against the earlier posterior in both splits.
   This tolerance is 1.28 nats over a complete suffix.
4. Advance to a timing study only on binding, retention and a robust
   gain over global together.

Weighting against flat and updating against both selected and fixed are
separate robust-gain diagnostics. Neither is a substitute for the primary
criteria. These histories have been used repeatedly in development.

## Logical cost

The synopsis occupies 992,510 typed bytes including control normalizers.
Building it processes 282,624 page tokens. Selecting once amortizes the
distinct-mask probes over 256 forecasts. A successful choice requires
one remote index and at most two calibrated specialists per token.
Abstention needs only recent. Count selected index bytes separately
from the backed archive. A deployment can retain all 23 indexes, or keep
the underlying tokens and construct one selected index. Both must pay
for the synopsis and the chosen lookup. These counts exclude scratch
and model storage, and cannot establish end-to-end speed.
