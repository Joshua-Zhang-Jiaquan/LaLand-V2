# Independent paired bits-per-byte audit

Use the same authenticated metadata and token losses passed to [the paired reporter](../shared_overlay/paired.py). The checker has no model or archive dependency, reads no files and emits no document-level information.

```python
from shared_overlay_verify import verify

summary = paired.summarize(meta, terms)
narrowed = verify(meta, terms, summary)
```

For an existing report, pass its `results` field as the third argument. A mismatch raises `ValueError`. Both Boolean returns signify successful verification. The result is true only when the 95% lower limit for the posterior's narrowing exceeds zero. A smaller F2 minus Qwen gap can still favor Qwen in absolute bits per byte.

The checker sums token losses within documents and forms signed document numerators for 36 statistics. It divides each domain sum by its target bytes and ln(2), then weights the four domain rates equally. It counts the multiplicity of each sampled document in 10,000 paired draws within domain, recalculating byte denominators for each draw. It computes intervals with inclusive standard-library quantiles and checks every leave-one-document-out range. The numerical tolerance is 10⁻¹² absolute. Sign counts retain the reporter's FP64 reduction order to preserve exact ties. The primary zero boundary is strict.

NumPy supplies the original FP64 arrays and the registered PCG64 draws. The caller remains responsible for authenticating label order, traces, cache lookups and the original baseline. This check addresses the exploratory development comparison on 16 shared documents only.

Run the synthetic tests from `experiments/icml2027`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest shared_overlay_verify.test_verify -v
```
