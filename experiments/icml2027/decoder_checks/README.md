# Sparse generation with the trained 200.7M F2 checkpoint

[Generated-input protocol](DESIGN.md) · [Aggregate results](trained-8954.json) · [Implementation](../dual_greedy/README.md)

The [step 8,954 model](../window_gain/evidence/windows-8954.json) produced
the same base greedy ID as native generation on all 20 decisions. Across
four probability rules, **80 of 80** greedy decisions matched a dense FP64
calculation. The largest loss discrepancy against that oracle was
1.78 × 10⁻¹⁵ nats. The two CPU runs reproduced the same report.

| Visible synthetic prefix | Base ID matches | All rules vs dense | Largest absolute difference from native, nats | Largest candidate set |
|---:|---:|---:|---:|---:|
| 4,124 | 10 / 10 | 40 / 40 | 0.00007667 | 34 |
| 65,308 | 10 / 10 | 40 / 40 | 0.00010416 | 33 |

Each sequence starts with four forced tokens that complete a 32-token
block, followed by six generated IDs. An independent clean-block reference
commits all 32 IDs. A second session consumes the ten observed IDs and
reproduces the greedy decisions, log losses, odds and index activity.
The inputs deliberately invite copying. All 20 positions had an active lexical match. The larger
example repeats a motif near the beginning of its generated history and
exercises the full lookup distance.

Both runs pass the numerical tolerance of 0.0002 nats fixed for this
decoder check. Both exceed the 0.00004 tolerance used in the
[earlier sparse-greedy experiment](../sparse_greedy/README.md), which
remains a failed score comparison. The FP64 oracle directly tests the
sparse arithmetic on the adapter’s emitted logits and pointer terms.
The native comparison uses the model's own FP32 normalization. These
results do not establish bitwise identity with native probabilities.

The test exercises a trained model with generated IDs. It cannot estimate
language quality, natural copying frequency, speed, or comparative memory
on a GPU. The streaming candidate still scans the full vocabulary.
Before adoption, measure prefill and decode independently, include index
updates and compare to native generation on identical hardware.

## Reproduction

From `experiments/icml2027` with the CPU dependencies installed, the
first command checks generated inputs and decisions. The second verifies
the registered profile, payload, model type and trained inference. It
needs the original step 8,954 checkpoint. The model never sees labels
before scoring them.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s decoder_checks/tests
python -B -m historical_reader decoder_checks.run --root "$ROUND_FOUR" \
  | cmp - decoder_checks/trained-8954.json
```
