# Should the reader trust a distant vote again?

The [fixed-share intervention](../remote_abstain/README.md) left the value of keeping distant short votes unresolved. Receipt of a wrong vote can be harmful. This follow-up tests whether the likelihood of **previously accepted** words can tell us how much of a current vote to retain. Freeze this design and both panels before computing this set of trajectories. The parent means, the packed abstention results and the previous horizon studies are known. These are development comparisons on reused inputs. No parameter fitting, new model call, checkpoint choice or sealed input is permitted.

## Two populations, one law

All forecasts use the original F2 model at step 11,778, seed 42. Its frozen native distribution includes the trained pointer and has a 4K neural window. An auxiliary index can see older words. Reuse the two established production orders below, without pooling or exclusions beyond the parent rules.

| Panel | Histories | Reciprocal pairs | Domains | Sequence width | Distant opening | Recent width |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Ordinary | 240 | 120 | English, Chinese, math and QA | 16,384 | 12,288 | 4,096 |
| Packed | 40 | 20 | English and Chinese | 524,288 | 258,048 | 266,240 |

Score every one of the final 256 accepted words in order, for 61,440 and 10,240 targets respectively. The [ordinary record](../calibrated_cache/result.json) must reproduce SHA-256 `f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947`. The packed replay must reproduce the [calibrated](../archive_calibration/result.json), [rotated](../remote_value/result.json) and [fixed-share](../remote_abstain/result.json) results, ending at `74c1f6ad71401c699e52aa0b1a8eb93d0a57fc448d3737dd84c286f59ba1d840`.

Use both the intact history and its counterpart with the opening exchanged with its reciprocal partner. Rebuild each view independently. Include the calibrated recent-only view as a comparator. Match native distributions, suffixes, lookup and tie conventions with the parents. In a full view a distant occurrence has its **successor** in the opening. This implies a backward distance of at least 3,841 positions on Ordinary and 265,985 on Packed. A match crossing the boundary with a later successor stays local.

## Forecasts and causal updates

At each prediction take the [calibrated reader](../calibrated_cache/DESIGN.md) with its ordinary online state and current verified postings. On an exact match it keeps all ties for the longest match. On a miss it interpolates the shorter lists. Let K be this intact prediction. A returns the probability mass of all selected distant occurrences to the native distribution, exactly as in the [abstention control](../remote_abstain/DESIGN.md). Local occurrence weights stay fixed. Their IDs may overlap distant ones. Do not refit the inner reader or feed altered votes back into it. The same inner K updates its own calibration after observing the accepted ID on every path.

Combine K and A by a scalar weight w known before observation. The additional state operates on the **predictions**, without issuing a second query. Start each 256-step forecast fresh. Never reset at internal block boundaries. An eligible step has a selected distant occurrence. At every other step K and A coincide and all trust weights remain unchanged. Record the dynamic rates as one half on those steps, and exclude them from eligible-rate summaries.

| Name | Weight on K before the outcome |
| --- | --- |
| keep | One |
| return | Zero |
| half | One half |
| pooled | Global posterior for K versus A with equal initial probabilities |
| split | Separate such posteriors for the exact and short gates |
| switch | Separate posteriors with probability 1/32 of switching after each eligible observation at that gate |
| safe | A document-wide posterior over split, switch and half, starting uniformly |

For pooled and the active split gate, update odds by multiplying by K(y)/A(y) after accepting word y. For switch apply that same Bayesian update and then map the new probability p to 1/32 + 15p/16. This allows a return from an early mistake. For safe mix the three current weights using the three prior probabilities. After predicting, multiply each prior probability by its component's current likelihood of y and normalize. Inactive gates retain their states. Use stable likelihoods even if an outcome has no sparse support. The candidates, native probability and inner calibration are shared. No next-token score may enter the choice of weight.

### Prefix guarantees and arithmetic

The cumulative likelihood of pooled is the average of the K and A products. For split it is the product of one such average per gate, including the common likelihood on ineligible positions. The cumulative likelihood of safe is the average of the three component sequence likelihoods. These identities follow by cancelling the normalizing factors at adjacent Bayesian updates. They also hold at the empty prefix. On any prefix from reset, the following upper bounds hold for excess cumulative negative log likelihood in nats.

| Path | Comparator | Upper bound |
| --- | --- | ---: |
| pooled | Better of always K and always A | log 2 |
| split | Best of the four gate-specific constant K/A assignments | log 4 |
| safe | Best of split, switch and half | log 3 |
| safe | Best of the four gate-specific constant K/A assignments | log 12 |

These bounds concern each recipient's cumulative loss. They give no guarantee against an arbitrary interior interval or a different lookup. Verify each probability mixture including native mass, every pre-observation rate, every observed loss and every prefix bound. Require independent high-precision reconstruction from just K and A likelihoods and the active gates. Maximum discrepancy 2 × 10⁻¹⁰. Count eligible events, active gate calls, positive and negative effects, average rates by gate and the largest per-recipient harm versus keeping and returning. Keep case-level outcomes private.

## Decisions

Safe is the only designated candidate. Use ten paired contrasts per panel in the listed order. Positive differences favor the second item. Each contrast averages over **all** scored tokens per recipient.

1. Keep minus safe
2. Return minus safe
3. Half minus safe
4. Pooled minus safe
5. Split minus safe
6. Switch minus safe
7. Recent calibrated minus safe
8. Safe with an exchanged opening minus safe
9. Native minus safe
10. Keep with an exchanged opening minus safe with an exchanged opening

Use the same intact view unless specified. For each panel first average the two directions of every reciprocal pair. Resample pairs within each domain, independently drawing the original number with replacement. Average domains equally. Use NumPy 1.26.4, PCG64 seed 42, 10,000 draws, one shared set per panel. Compute each bootstrap standard deviation with ddof 1. For each draw use the maximum absolute deviation from the observed mean divided by the corresponding fixed standard deviation. Use the 97.5th percentile of these maxima per panel for a two-panel Bonferroni allocation of 5% family error. Require a positive simultaneous lower limit for a gain. Effects constant within each stratum or with scale at most 10⁻¹⁵ remain unresolved. Report paired signs at tolerance 10⁻¹², pointwise 95% percentiles and means by domain. Removing up to the three largest positive pairs is descriptive only.

* To support adaptive trust over simpler rules on one panel, require positive simultaneous lower limits for contrasts 1–4 and a mean gain of at least 0.002 nats over keeping. Both panels must pass to support consistency across these development settings.
* To support useful additional history on a panel, require positive simultaneous lower limits for both 7 and 8. Report this separately from trust. Never combine the two sample sizes.
* Do not select a different path if safe fails. The two panels are familiar, and long histories are packed. No inference about continuous long-document comprehension, new domains, native model memory, speed or transfer follows. This policy adds a recurrent scalar update to the external vote distribution. It cannot isolate the value of a second neural query or a diffusion update.
