# Distance review for constructed 524,288-position streams

The [registered comparison](../confirmation/README.md) pools five original-key distance bins into one recovery estimate per language. The [blind audit](../claim_audit/README.md) regrades the underlying answers. This additional offline profile tests whether that mean hides a weak distance bin and checks what each intervention can measure. It leaves the registered endpoints, thresholds, secondary family and Holm procedure unchanged. It cannot authorize access, promote a model or establish a benchmark win.

## What the design can measure

Distances count positions from the end of a 12-ID record to the beginning of the eight-ID query. At width 524,288 the query begins at `q = 524288 - 40`. An original page begins at a positive multiple `p` of 16. The old record gap is `g = q - (p + 12)`. This audit uses the strict `g > 262144` subset. The generator places a new value for the same key at `p + 16 * floor((q - p) / 32)` and an unrelated key at `p + 16`. Enumerating all 16,380 permitted old gaps gives the following ranges.

| Evidence | Distance to query | Interpretation |
|---|---:|---|
| Original key | 262,156–524,220 | Net exact compares intact and removed prompts in five remote bins |
| Replacement value | 131,084–262,108 | Every replacement is closer than 262,144. Successful updating says how well the model chooses a nearer revision over an older distant value |
| Unrelated key | 262,140–524,204 | Sixteen positions closer than the original. One permitted placement crosses the cutoff and others shift bins |

**The number of remote replacement trials is necessarily zero.** A claim about using a replacement farther than 262,144 would require a separate prospective design with both records beyond that gap, intervening distractors, and independently authorized sources. The current results describe controlled bindings. Natural document comprehension, answer addressability, causal effects of routing and independent source provenance each require separate evidence.

## Offline use

Use only previously authorized witnesses. The [claim audit schema](../claim_audit/README.md) and its preflight govern the original five external commitments, scope, chronology, independent custodians, role separation, blinded predictions, serving receipts and reference targets. Verify source eligibility, shared assignments and exclusion evidence separately under [source audit](../source_audit/README.md). Confirm the original launch, cost trace, checkpoint crossings and execution provenance with the trusted operator. A digest binds a record to an earlier commitment. External evidence must establish when each record was committed and who authenticated it.

Before examining cases, independently record the result of
`profile_id(published=published, registered=registered)` from the trusted release. It binds this package's Python sources, the upstream analysis and both case-free proposals. Store this digest and all original commitments separately from received files. Any analysis first defined after examining outcomes remains exploratory. Under a separate authorization for review, provide inert JSON metadata and the original trusted lazy reader.

```python
from distance_review.review import profile_id, review

report = review(
    profile=recorded_profile, intent=intent, published=published,
    registered=registered, handoff=handoff, lock=lock, expected=expected,
    seal=seal, sealed=sealed, receipt=receipt, audited=audited,
    reader=open_private_section,
)
```

The reader yields immutable UTF-8 JSON bytes in a context manager, once each for `packet`, `predictions` and `targets` in order. Metadata checks precede access. The existing audit authenticates the schedule, exposures and output archive, then regrades every far answer against the targets. A compressed in-memory copy of the same packet supplies its verified outcome bits. Distances, panel alignment, means, paired seed effects and rates are cross-checked without another data access. A malformed record or failed integrity check raises a generic error. No file loader, model, case download or job interface is present.

The report contains aggregate results and public seed labels. Keep it restricted until a reviewer checks disclosure risk, including differencing small cells against other reports. Empty bins and single-document bins report their count and withhold outcome summaries. The full answer witnesses stay under the original custody policy. The verification of generated answers does not independently reproduce inference, route IDs, page retention or language likelihoods.

## Reading the report

- `clocks` reports each candidate and control pair in seed order. Equal positions require the full 10B schedule. The cost comparison uses the registered trainer H100-hour clock. It checks both target overshoot and the actual paired difference relative to the lower hours with a maximum tolerance of 2%. The report shows exposure in the 524,288 stage, stage bands, relative positions, parameters and executed FLOPs. This clock excludes claims about scheduler cost or matching every FLOP. Changes to trace identities between bases and reuse across independent runs fail verification.
- `distance_comparison_withheld` leaves diagnostics empty if the parent marks either match, stage-boundary qualification, cost target or 524,288 exposure as failed. `additional_diagnostics_only` indicates that both comparison bases are available. Neither status summarizes the separate language, memory and serving gates.
- Under `diagnostics[basis][language]`, `registered_pooled_net` is the original 100-document distance estimate. The registered far check uses the lower bound on the **candidate's own** net exact. The paired gain is the candidate net minus the control net. Both are distinct from intact accuracy. The study's separate primary comparison uses matched hours and the full controlled panel.
- `by_original_depth` contains bins 5 through 9 under `floor(10 * g / 524288)`. Each has 20 different document clusters in English and 20 in Chinese. An outcome is the exact four-ID intact indicator minus the exact indicator after removal. The signed difference retains removal-only successes. `minimum_over_depths` exposes the weakest original bin for each measure.
- `by_evidence_location` reassigns cases to the actual old, replacement and unrelated record locations. Counts of trials include all seeds on the same documents. The initial slot-zero argmax and generated four-ID match are distinct. Stale errors are scored by old distance, latest successes by replacement distance, and unrelated accuracy changes by the unrelated record's distance. Each observed group has a descriptive pointwise paired interval from `evaluation.decision.paired` with equal case weights. The stale difference is less favorable when positive. The change in unrelated accuracy is after minus before. Conditional preservation separately reports how many before-correct answers remain correct. A zero before-correct denominator leaves that rate unavailable. Between-arm preservation rates condition on potentially different cases.
- For the five original bins, 10,000 crossed bootstrap draws use generator seed 69033217. Each draw samples training seeds once for all groups. Within each language and depth, one draw of documents is shared across both roles, both bases and every sampled seed. Confirmation uses seeds 42–44. Transfer conditions on seed 45 with document uncertainty only. Repeated use of a case never increases the independent document count.
- The pointwise interval `ci95` uses bootstrap percentiles. The additional one-sided lower band subtracts the 95th percentile of the maximum centered estimation error over 40 fixed cells covering two bases, two languages, five bins and two quantities (candidate net and paired gain). It is an approximate simultaneous diagnostic. It has no registered hypothesis test. Three training seeds provide weak information about seed variability. `constant_draws` marks empirically degenerate distributions, including all-success cells.
- `conditional_document_lower` is a conservative cross-check conditional on the exact trained weights, independent source sampling within each bin and the fixed study design. For each document the average over seeds lies in `[-m, m]`, with `m = 1` for net and `m = 2` for gain. A one-sided Hoeffding bound and a union bound over the same 40 cells subtract `2m * sqrt(log(40/0.05)/(2*20))` and clip at `-m`. Shared assignments between cells are allowed. This bound gives no guarantee on future training seeds or an unverified source population.

## Synthetic checks

The three-seed counterexample gives every intact English answer full credit. Removing the evidence leaves all answers correct in the farthest bin alone. The synthetic pooled candidate net is 0.80 with a degenerate bootstrap interval of [0.80, 0.80]. Farthest-bin net is zero. These are constructed test values with no model run.

From the integrated checkout, run the tests with the matching public source dependencies.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MALLOC_ARENA_MAX=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -p no:cacheprovider experiments/icml2027/distance_review/tests
```
