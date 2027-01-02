# Can a revised query find better evidence at the same search budget?

[Protocol](DESIGN.md) · [Inputs](addresses.py) · [Features](features.py) · [Training](training.py) · [Scoring](evaluate.py) · [Incremental measurement](../sketch_clock/README.md)

The full contextual F2 reader has a strong loss result at 16K but still searches the prefix. This experiment fixes the number of postings inspected at each forecast. It compares two ways to spend the **same 96 slots** after the same first prediction. F uses the original query and R feeds the first prediction back into the query. Only the key for the last 32 slots differs. Each arm learns its own final coefficients on the same training rows. The [second internal F2 query](../refinement_trial/DESIGN.md) stays enabled in all four policies.

## Bounded reader decision at 16K

**Keep the bounded single search as the low-cost baseline.** On 64 familiar development histories, adding semantic keys to lexical lookup helped. A second search also lowered loss, but using feedback to pick its address gave no clear additional benefit. The full contextual reader still leads by a large margin.

[Primary comparisons](PRIMARY.md) · [Address and history controls](INTERVENTION.md) · [Aggregate record](result.json) · [Frozen fit](../sketch_fit/README.md) · [Implementation cost](../sketch_cost/README.md)

### Results on the same accepted words

The seed 42 F2 checkpoint at step 11,778 saw the full 16K context in all rows. Each document contributed the final 256 next-token predictions. There were 16 documents per domain and 16,384 predictions per row. Lower loss is better. Greedy hits are descriptive.

| External reader | Posting limit per prediction | Loss in nats | Greedy hits |
|---|---:|---:|---:|
| Native F2 | — | 3.479843 | 6,361 |
| Calibrated copy | — | 3.040960 | 7,539 |
| L · Lexical | 32 | 3.005661 | 7,510 |
| S · One semantic lookup | 64 | 2.963880 | **7,586** |
| F · Two, original address | 96 | 2.957901 | 7,579 |
| R · Two, feedback address | 96 | **2.957583** | 7,568 |
| Full contextual reference | — | 2.640240 | 8,252 |

Bold entries identify the best bounded point estimates. Their different rankings matter for the design. S gave 18 more hits than R and used fewer lookups. The cap covers postings, before deduplication and up to 15 native candidates. The index payload was 7,424,072 bytes per 16K history. None of these counts measure full request time, training cost or hardware memory.

### Which component helped?

* **Searching by content.** Moving from L to S saved 0.041781 nats per target [0.025911, 0.057652]. The second lookup with the original query saved another 0.005979 [0.000523, 0.011434]. These compare complete policies with separately fitted coefficients.
* **Revising the query.** F minus R was 0.000318 [−0.003776, 0.004412]. The joint interval spans zero and the observed mean missed 0.002. In the [factorial comparison](../sketch_intervention/DESIGN.md), the address changed posting sets on 14,193 targets. Holding the scorer fixed gave gains of 0.000014 and 0.000080. Neither cleared its joint interval. The descriptive split assigned 0.000047 to address choice and 0.000271 to the scorer. Only English favored R over F on average.
* **Competition with other readers.** R beat calibrated copy by 0.083377 [0.047797, 0.118956]. It trailed the full contextual reader by 0.317344 [0.257542, 0.377146], well outside the 0.05 retention margin. The readers differ in both evidence and scoring. This gap alone cannot identify the missing feature.
* **External memory length.** Holding the 16K neural input fixed, R improved by 0.084359 [0.019919, 0.148799] over an external index rebuilt from the final 4K. For the 970 targets seen only before that crop, R got 135 correct versus 94. Their loss gain, weighted across all targets, was 0.025514 [−0.000788, 0.051817]. This misses the registered attribution check. These comparisons concern external lookup, with no change to the decoder window.

Intervals are simultaneous 95% bands within each registered family of seven or thirteen effects, using 20,000 paired document draws stratified by domain. There is no correction across successive research decisions on these familiar histories. No held-out or training decision follows. A [separate comparison](../sketch_local/DESIGN.md) combines a shorter neural window with longer lexical memory.

### Where R loses to contextual memory

A follow-up split uses the [same checkpoint and accepted targets](../context_trial/result.json), [unseen-word loss](../mass_feedback/result.json) and [greedy changes](../history_strata/result.json). A repeat has already occurred in the accepted prefix. The contribution weights each conditional loss difference by that group's share of all targets.

| Accepted target | Count | R loss | Contextual loss | R hits | Contextual hits | Contribution to R minus contextual |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | 15,144 | 2.555360 | 2.184825 | 7,492 | 8,186 | +0.342491 |
| First occurrence | 1,240 | 7.869893 | 8.202167 | 76 | 66 | −0.025148 |

R lost 694 net hits on repeats and gained ten on first occurrences. This descriptive split was calculated after the main result, without paired intervals. It motivates checking whether the correct repeated word made each candidate list and how the readers scored shared candidates. A listed word is distinct from a word receiving probability through a residual group. The placebo matches address bit changes but occupied 376,302 slots, compared with 463,894 for R.

### Audit and reproduction

The [first attempt](../sketch_layout/README.md) stopped on a floating-point discrepancy when identical postings were packed differently. Both complete replays used a fixed feature order for the final F and R logits. At equal postings, 13,332 paired head checks passed. Compared with the original arithmetic over all 64 histories, the largest primary loss difference was below 4.5 × 10⁻¹⁵ nats. Greedy decisions and all primary decisions agreed. All 448 suffix changes preserved the 180,480 checked prefix comparisons exactly. The previously recorded CPU timings describe their own implementation.

From `experiments/icml2027` run the following to reproduce both tables from the public record.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m sketch_trial.check_result
```

The verifier checks the result, fitted record and numerical implementation digests, domain means, hit identities, intervals and criteria. Two reductions of the authenticated records matched byte for byte. An independent calculation reproduced all 20 joint comparisons within 4 × 10⁻¹⁶ in the stored checks. Raw evidence, model traces, fitting records and document-level resampling inputs remain private.

## Index budget and costs

The [native index](../sketch_index/README.md) uses 7,424,072 bytes at 16,384 positions. At capacity 524,288 its layout would need 13,518,920 bytes. This second number is an allocation formula. Decoder costs, projection constants, workspaces and adapters are separate. The model still has to calculate probabilities and select the native leading words.

The batch evaluator has the entire projected matrix and the offline score table for auditing. Its allocation and repeated prefill costs do not describe serial decoding. Use the one-index [serial version](../sketch_clock/README.md) for timing. Only a real end-to-end measurement can establish deployment cost.

## Data contracts

* The private training input is a fixed 240 × 16,384 array. Verify its [fingerprint and split](DESIGN.md), source weights, causal state ordering and lack of complete-row or target-suffix duplicates with the development panel before admitting its captures. The first 192 rows fit every arm. The remaining 48 measure all arms after training. They do not alter the fit.
* Each authenticated record supplies a uint32 word array, the pre-emission decoder states as uint16 BF16 bits and a native score trace. The [projection](projection.py) accepts FP32 states as well. The code at position t comes from the decoder before the actual word t. Only accepted words and their associated codes enter the live index. The query update requires the real coordinates to encode to the matching original codes. The separately supplied first-occurrence map can resolve scores only for entries already visible at that position.
* The native top 16 and target are recorded in FP64. Other stored score entries are FP32. Give the native winner the first feature slot on ties and reserve a highest unlisted candidate. The adjusted law chooses the lower ID among the maximum-score listed candidates and that reserved representative. Equal scores beyond the supplied top 16 can have other IDs. The [zero adjustment audit](evaluate.py) logs exact ties and near ties affected by score storage separately. It also measures normalization repairs and loss clipping.
* Prompt-only projection moments and word frequencies use the same 192 fitting prompts. Their 256 supervised targets per document are excluded. For feedback, S trained on the odd rows supplies the forecast for each even training row and conversely. Include all fitting rows when generating S predictions for validation or development. This rule prevents the current label from choosing its own training query through its fitted S coefficients.

## Fit and freeze

In the example, `read_training(i)` verifies one fitting record and returns words, states and trace. Use a generator for each fit so the large candidate arrays need not coexist. A private implementation can cache validated row batches. Preserve the order in `FITS`. Call `optimize` only after setting the BLAS thread variables to one.

~~~python
from sketch_trial.projection import fit_transform
from sketch_trial.training import FITS, TRAIN, generate, optimize
from sketch_trial.evaluate import evaluate

def prompts():
    for i in TRAIN:
        words, states, _ = read_training(i)
        yield words[:-256], states[:-256]

transform = fit_transform(prompts())

def rows(name, first=None):
    arm = name.split("_")[0]
    for i in FITS[name]:
        items, _ = generate(i, *read_training(i), transform, first=first)
        yield items[arm]

theta, details = {}, {}
for name in ("L", "S", "S_even", "S_odd"):
    theta[name], details[name] = optimize(rows(name), name)

folds = {k: theta[k] for k in ("S_even", "S_odd")}
for name in ("F", "R"):
    theta[name], details[name] = optimize(rows(name, folds), name)

final = {k: theta[k] for k in "LSFR"}
for i in range(192, 240):
    scores, audit = evaluate(*read_training_validation(i), transform, final)
    record_all(i, scores, audit)
~~~

Reject a non-converged fit. Before evaluating any of the 64 reused histories, freeze hashes of the data receipts, all six fits, normalizer, code and complete 48-row training-validation report. On the development panel use the original frozen native, calibrated and contextual scores. Pass those together with L, S, F and R to the [paired comparison](../sketch_report/README.md). Report every comparison, regardless of whether R wins.

## Generated checks

Run from the experiment directory with Python, NumPy, SciPy and a C++17 compiler.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for package in sketch_index sketch_law sketch_trial sketch_report sketch_clock; do
  python -B -m unittest discover -s "$package/tests" -v
done
python -B -m sketch_clock.tests.generated
~~~

The fixtures exercise prefix edits, address ordering, tie and clipping rules, the feedback no-op, disjoint folds, a small optimization and the [incremental implementation](../sketch_clock/README.md). These tests do not grant access to additional data or release any model.
