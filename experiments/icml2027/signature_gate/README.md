# Verify a frozen two-rule comparison on training data

The [protocol](DESIGN.md) fixes the two scores, three roles and reporting rules. This package has no development or evaluation loader. It produces proposal counts, including failures, without generating a model answer. Neither score can replace a screen arm. Read the [earlier ordering result](../../../results/icml2027/screens/CALIBRATION.md#why-a-different-cutoff-cannot-rescue-this-score) for the reason to test this small nonlinearity.

## Reproduction

Use a checkout containing the pinned public inventory, training aggregate and synthetic reader weights. Set `DATA` to the existing training store, `SELECTOR` to the previously verified support selector, and `OUT` to an empty, absolute, owner-only directory outside the checkout and training store. Run in the original CPU environment. Only the generated unit tests work without these private inputs.

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s experiments/icml2027/signature_gate/tests
python -m signature_gate source
```

Review the printed source digest against the recorded release before assigning `SOURCE_PIN`. Both fits must run in separate processes. Each process reads FIT and CAL and writes both scores into one immutable private file.

```bash
for name in a b; do
    python -m signature_gate fit --source-sha256 "$SOURCE_PIN" \
      --data "$DATA" --selector "$SELECTOR" --out "$OUT/fit-$name.json" || exit 1
done
cmp "$OUT/fit-a.json" "$OUT/fit-b.json"
```

Verify that both printed digests equal the file hashes. Record the shared digest outside the output directory before replay. The audit reads OUT only after both fits and the original FIT and CAL inventory pass. U32 row hashes, member identities, source content and normalized prefix hashes must be disjoint across roles. Several source documents can contribute to one packed row. No such check establishes semantic independence.

```bash
python -m signature_gate audit --source-sha256 "$SOURCE_PIN" \
  --data "$DATA" --selector "$SELECTOR" \
  --first "$OUT/fit-a.json" --repeat "$OUT/fit-b.json" --fit-sha256 "$FIT_PIN" \
  --out "$OUT/training.json"
```

The private fits contain learned weights, score cutoffs and table keys. Keep both outside Git. A second aggregate run must use a different output name. Validate its printed digest and require byte equality before reporting.

## Interpret the measurements

- `linked.all.accepted_correct` counts successful complete proposals by rule and reports paired changes. The denominator for the primary contrast includes all 16,384 questions, even when four proposals were unavailable. Correctness considers only scored slots. `eligible_by_key` splits complete proposals by presence of the signature on eligible FIT examples. The lookup abstains on every unseen key, while the affine rule can still activate there. Coverage and acceptance are different quantities.
- `accepted_by_support` counts contributing FIT rows per key. An accepted signature with many rows can still describe the same repeated format. Repeated queries contribute to the frequency table. They do not supply independent document replications.
- `ordinary.activated_union` counts each packed row once across lengths. `by_length` reports blocks, rows, coverage and a worst-case language-loss bound using all 256 positions per suffix. The fixed prefix route itself can change loss. No estimate of that contribution is made here.
- A compact representation of one lookup entry uses 16 one-byte feature values and two unsigned 16-bit counts for positive and total examples. FIT contains at most 40,960 eligible observations. The code reports that 20-byte payload times the number of keys. Python object overhead, indexing, metadata, row-support diagnostics, feature extraction, GPU access and timing are separate. A lookup adds no further retrieval of historical pages.

## Check the released aggregate

The [training report](../../../results/icml2027/screens/SIGNATURE.md) records both fit and replay digests. From the repository root, the public checks use only the Python standard library. They verify the released code hashes and count identities. Repeating the measurement itself still requires the private training store and selector.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -m signature_review.review
python -m unittest discover -s experiments/icml2027/signature_review/tests
```
