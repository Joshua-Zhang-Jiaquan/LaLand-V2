# Numerical error in S17 on ordinary development text

[Design fixed before measurement](DESIGN.md) · [Published aggregate](evidence.json) · [Earlier signed-value stress test](../value_check/README.md) · [Reader comparison](../../../results/icml2027/screens/SHARED.md)

**We found no large subtraction error on the eight documents examined.** The worst absolute error in the normalized value was 1.676 × 10⁻⁵. The sample contains no error above the diagnostic threshold of 10⁻⁴, so it cannot estimate the sensitivity of the proposed checks. We retain the existing training and scoring paths.

## Measurement

This is the frozen additive lexical S17 checkpoint at step 512, seed 42. Use the first two documents in each of four ordinary development strata chosen for the earlier [score check](../shared_dev/README.md). Both views use the same documents. No labels, optimizer step, answer generation, decoder head or change to the bank. One CPU thread performed the BF16 forward pass, with the original FP32 background accumulation.

The [independent reference](reference.py) recomputes positive and negative softmax key features in FP64 on the **same projected keys and values**. It sums only retained page writes. The automatic recent page and the selected older pages never enter this sum. Let `N` be the measured numerator and `B` its matching feature mass. Stars denote the reference. Within each nonempty query take the largest absolute difference `|N/B − N*/B*|` over heads, features and value coordinates. The table reports the median, linearly interpolated 99th percentile and maximum of that quantity. Empty queries must have exactly zero state and are excluded from ratios.

| Preparation | Positions | Nonempty queries | Median | P99 | Maximum | Alarms |
|---|---:|---:|---:|---:|---:|---:|
| Full lexical | 4,096 | 1,008 | 4.10e−7 | 2.30e−6 | 1.68e−5 | 4 |
| Full lexical | 16,384 | 4,080 | 3.73e−7 | 6.63e−7 | 1.53e−5 | 5 |
| Suffix lexical | 4,096 | 64 | 4.82e−7 | 6.55e−7 | 6.64e−7 | 0 |
| Suffix protected | 4,096 | 64 | 4.82e−7 | 6.45e−7 | 6.64e−7 | 0 |
| Suffix lexical | 16,384 | 64 | 5.02e−7 | 7.61e−7 | 7.91e−7 | 0 |
| Suffix protected | 16,384 | 64 | 5.03e−7 | 7.08e−7 | 7.43e−7 | 0 |

The full preparation visits every 32-position boundary in batches of one, including 16 empty backgrounds at each length. The largest full-row relative mass error was 4.09e−6, the largest absolute numerator difference divided by reference mass was 7.47e−6 and the largest relative Euclidean error for the entire state was 2.76e−7. The largest absolute archived value was 4.96875. All nonempty queries had positive mass. The one-sixteenth residual mass check flagged nine queries. The original stage check and both signed-value criteria flagged none. These are diagnostic counts measured on the unmodified result. No repair was applied.

The suffix calculation commits the prefix in the shared reader and prepares only the last 256 positions in two-document batches. Lexical selection agreed with full preparation on all 128 repeated queries. The protected route kept every first older page and changed the companion seven times at 4K and ten at 16K. Repeated rows cannot be pooled as new independent observations.

These measurements exclude projection error relative to a full FP64 model. They cover one checkpoint and two overlapping context lengths. The [retained-value counterexamples](../value_check/README.md) still apply. The observations do not establish error bounds for language probabilities, gradients, gated memory, longer contexts or accelerator implementations.

## Reproduce

From the repository root the standard-library check verifies aggregate and implementation hashes, denominators, threshold counts and summary ordering. The unit tests also exercise synthetic cases with PyTorch and the dependencies of the frozen reader.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -S -m value_sample.review
python -m pytest --import-mode=importlib -q experiments/icml2027/value_sample/tests
```

The private replay additionally requires the original approved data base, S17 checkpoint and [earlier separate-reader text packet](../chain_dev/README.md). The worker validates both document views and their suffixes against that receipt. Supply absolute private paths, a pre-existing private directory outside the repository and two unused output names. Reproduce the runtime recorded in [the evidence](evidence.json). The expected source digest is fixed independently of the command output.

```bash
set -eu
umask 077
SOURCE=607a3bbb71af8098231b54e9357bafd75a79936730a2ff2ae12a0b2984f2b030
test "$(python -m value_sample.worker --identity)" = "$SOURCE"
for RUN in first second
do
    python -m value_sample.worker --data "$DATA" --checkpoint "$CHECKPOINT" \
        --earlier "$EARLIER_TEXT" --out "$PRIVATE/$RUN.json" --expected "$SOURCE"
done
cmp "$PRIVATE/first.json" "$PRIVATE/second.json"
cmp "$PRIVATE/first.json" experiments/icml2027/value_sample/evidence.json
```
