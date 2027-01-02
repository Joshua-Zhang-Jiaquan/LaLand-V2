# Calibration transfer on the shared 4K panel

[Fixed design](DESIGN.md) · [Prior panel](../backoff_shared/README.md) · [Cache rule](../calibrated_cache/README.md)

This is an exploratory replay on 16 familiar development texts, outside
the 240-source ordinary comparison. The five signed gains use the previous
adaptive reader as the reference. Calibrated and constant policies start
from each reader's native probabilities and share the same R. The constant
comparison isolates updating the copy fractions against one specified fixed
pair. Comparing calibration with the previous adaptive predictor changes
several components together. Neither lever changes the neural weights.

## Reproduce

From `experiments/icml2027`, use the historical CPU environment and the same
five private directories as [backoff_shared](../backoff_shared/README.md).
Use a fresh private OUTPUT stem outside the repository. The historical
validator uses Torch for the archive checks. No inference, training,
checkpoint access or archive updates are requested.

~~~bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for pass in 1 2; do
  python -B -c 'from historical_reader import launch; import sys; launch(["-m","shared_calibration.run",*sys.argv[1:]])' \
    --pilot "$PILOT" --primary "$PRIMARY" --base-dir "$BASE" \
    --archive "$ARCHIVE" --overlay "$OVERLAY" > "$OUTPUT.$pass.json"
done
cmp "$OUTPUT.1.json" "$OUTPUT.2.json"
sha256sum "$OUTPUT.1.json"
~~~

The observer requires byte-identical reproduction of the parent before
processing its five aligned loss arrays. It repeats the prefix-only scans
and calls the original `calibrated_cache.measure.episode` with the separate
carry diagnostic disabled. That routine checks the streaming probabilities
against high-precision products. For each primary draw a separate calculation
using document multiplicities checks the byte-weighted difference.

Use the standard library for a public result and an independently witnessed
SHA-256. The verifier authenticates the linked inputs and checks contributions,
prefix bounds, levels, contrasts and decisions. Recomputing individual
probabilities and bootstrap intervals requires the private replay.

~~~bash
python -BS -m shared_calibration.table "$RESULT" --sha256 "$PIN"
~~~

## Generated tests

These use NumPy and the original Python scorers on two generated token
sequences repeated with unequal byte weights. They run without Torch.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s shared_calibration/tests -v
~~~
