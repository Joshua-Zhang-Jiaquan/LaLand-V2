# Can six 200M confirmation runs share a cost target?

**A pair can fit 2,400 H100-hours and still miss a common checkpoint at 524K.** The four rows below cover every pairing of the [38-screen development picks](../../../results/icml2027/qualification/shortlist-38.json). Phase C still has to resolve its first published crossings, score continuations and select one model per class under the existing rule. This exercise makes no selection, chooses no target and grants no permission to train or score.

## Projected trainer H100-hours

Each cell covers two fresh 10B runs per seed at seeds 42, 43 and 44, for 60B positions. **Bold** marks a projected total within the ceiling and at least one common window passing the necessary timing and budget checks below. A plain number still prices full exposure even when there is no such window. All longer-width rates and evaluation costs are assumptions.

| Loop / single | Profile | 2,048 average | Flat retrieval | 1× | 2× | 4× | 8× | 16× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S30 / S27 | 346.1 | **438.2** | **407.8** | 488.4 | 674.4 | 1046.4 | 1790.4 | 3278.3 |
| S30 / S37 | 328.6 | 381.6 | 362.0 | 458.7 | 635.1 | 988.0 | 1693.7 | 3105.2 |
| S28 / S27 | **322.4** | **451.3** | **410.1** | 458.4 | **631.5** | **977.8** | **1670.4** | 3055.5 |
| S28 / S37 | 304.9 | 394.8 | 364.3 | 428.6 | 592.2 | 919.4 | 1573.7 | 2882.4 |

For S28 / S27 at 1×, the earlier final update costs 72.70 trainer H100-hours. Even there, 2% allows only 1.45 hours of overshoot. The assumed full 524K evaluation alone adds 1.81 and 1.82 hours respectively. Increasing modeled training time can make that fixed charge a smaller fraction of the clock. It also increases the total bill. The 16× case exceeds the phase ceiling for every pairing. Recheck actual throughputs and pre- and post-evaluation clocks at each stage. Preserve the registered winners and clocks even if the projections look unfavorable.

## Timing inputs

[Source checks](sources.py) replay the public [shortlist audit](../shortlist_audit/README.md) against three pinned files, including six objective reports, 32 component reports and the [timing fit](../../../results/icml2027/qualification/clock-fit-dec30-38.json). They verify a digest of the schedule, trainer and decision sources. Only timing inputs from the four picks enter the projections. Every arm has zero teacher preparation charge.

| Screen | 16K positions/s | 512 exit | Updates 513–2,048 | Other 513–2,048 | Projected 2,048 | Implied positions/s |
|---|---:|---:|---:|---:|---:|---:|
| S30 | 357,389 | 2.2581 | 4.9936 | 0.3752 | 7.6269 | 312,852 |
| S28 | 409,380 | 2.3174 | 4.3528 | 1.4277 | 8.0979 | 294,657 |
| S27 | 417,887 | 2.2739 | 4.2789 | 1.5036 | 8.0564 | 296,175 |
| S37 | 469,385 | 1.7915 | 3.8025 | 0.4388 | 6.0328 | 395,518 |

The profile column projects measured global speed from updates 21–120 at 16K onto every position. The second column amortizes the projected 2,048 bill over 1,073,741,824 positions. The bill includes the measured 512 exit, 1,536 ordinary update estimates, eleven regular evaluations and saves, and final evaluation through the price sampled before the last write. Each reference applies a single price per position with no further charges. The Phase C target plays no role in this calculation. One trainer H100-hour equals 450 seconds on eight H100s.

## Staged sensitivity

The remaining columns use the [confirmation worker](../confirmation_training/worker.py) schedule from scratch. They use the 16K ordinary time per position with explicit overhead in place of either average above. After 16K, multiply training time per position by the displayed factor for all four later widths. At 2×, training throughput halves. Flat retrieval uses 1× training time and keeps full evaluation cost fixed. In all numbered columns regular evaluation stays fixed because the natural suffix panel remains 16K. For full evaluation multiply the excess of final over regular 16K validation by width / 16,384, then add regular validation once. This stress assumption also scales any fixed work in the excess.

* The five endpoints are 8,834, 10,882, 11,394, 11,650 and 11,778. The 16K endpoint uses 16 rows of 15,936. Every profile counts 120 updates toward exposure. The second update runs twice and advances exposure once. Each width uses separate profile and continuation allocations. Allow 30 trainer seconds per start including initial loading. Price each in-process restore at one measured save estimate. These startup and reload assumptions have no hardware validation.
* Before a common pin, each path has ten launches, five extra update passes, 25 in-process restores and 113 writes. It prices 90 regular validations, 13 full validations including the historical one-hour alarm and one additional full 131K check at the 262K boundary. Coincident events are charged once. The independent 131K observer after 65K belongs to evaluation, outside the trainer clock. Its six approved durations would each have to be 20–120 minutes on eight cards.
* The table includes the largest incremental cost of a single hypothetical 524K pin per arm after accounting for overlapping validation and writes. The [JSON](projection.json) also reports totals before this surcharge. The two totals bracket modeled completion costs for any such pin under the stated assumptions. They do not bound actual scheduler bills. They exclude queueing, failed attempts, extra pauses, changes in profiling overhead and unmodeled provisioning or storage costs.

## Comparable exposure and resource limits

Equal positions always mean all 10B positions per model. For the stronger 524K timing check, the arms in each seed share the same ordered batches. Orders differ across seeds. The clock projection repeats each model's rates across seeds, so it cannot capture variation between seeds. The [window checker](../confirmation_window/README.md) tests a common time strictly after the slowest step 11,650 decision and through the earliest step 11,778 decision. The first 524K update follows 8,926,258,176 positions. Each first crossing triggers full development before recording its price and writing its checkpoint.

Each seed pair must cross in the same illustrative half of the last stage, with update 64 in the second half. Both the relative gap against the lower price and overshoot over the common target must fit 2%. The JSON separates timing windows from those also requiring six times the target and the six crossing prices to fit 2,400 hours. It includes the latter count without the half split as a sensitivity. Window counts describe disjoint intervals, never probabilities. Actual exposure bands and a single target require prospective registration.

The [parent budget](../phase_d_parent/roster.py) must cover the initial reservations and later allowance. The [dispatcher](../confirmation_ops/cohort.py) also accounts for settled charges, active reservations, unstarted parents, the 7,500-hour program ceiling and shared 32-card limit. The table assumes every stage gate passes. Hardware qualification, measurement of scheduler charges, independent clock replay, language results and separate transfer approval remain necessary.

## Reproduce

Run from the repository root with the standard library. The tool writes only its JSON to standard output.

~~~bash
cd experiments/icml2027
python -B -S -m finalist_budget | cmp - finalist_budget/projection.json
python -B -S -m unittest discover -s finalist_budget/tests -q
~~~
