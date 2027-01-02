# Can a revised query find better evidence at the same search budget?

[Protocol](DESIGN.md) · [Inputs](addresses.py) · [Features](features.py) · [Training](training.py) · [Scoring](evaluate.py) · [Incremental measurement](../sketch_clock/README.md)

The full contextual F2 reader has a strong loss result at 16K but still searches the prefix. This experiment fixes the number of postings inspected at each forecast. It compares two ways to spend the **same 96 slots** after the same first prediction. F uses the original query and R feeds the first prediction back into the query. Only the key for the last 32 slots differs. Each arm learns its own final coefficients on the same training rows. The [second internal F2 query](../refinement_trial/DESIGN.md) stays enabled in all four policies.

## What has been established

The implementation, generated checks and probability law are available. No fitted quality or serving speed is established here. The [native index](../sketch_index/README.md) uses 7,424,072 bytes at 16,384 positions. At capacity 524,288 its layout would need 13,518,920 bytes. This second number is an allocation formula. Decoder costs, projection constants, workspaces and adapters are separate. The model still has to calculate probabilities and select the native leading words.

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
