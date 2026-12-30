# Memory gates at the 512-update development screen

This exploratory analysis uses six existing seed-42 endpoints at 268,435,456 training positions.
The S08–S11 factorial analysis is **post hoc**. The S08, S11, S12 and S13 interaction was
specified in the [campaign](../campaign/README.md). Neither analysis affects nomination.

| Design | First factor | Second factor | Neither | First only | Second only | Both |
|---|---|---|---|---|---|---|
| Forget and write | Enable forgetting | Enable write gating | S08 | S09 | S10 | S11 |
| Memory and weighting | Enable both gates | Disable count adjustment | S08 | S11 | S12 | S13 |

Each main effect averages the two changes when a factor is enabled. The interaction is the
first factor's change with the second factor enabled minus its change with the second disabled.
Each edge names its subtraction order. Lower causal NLL is better. Positive context benefit
means lower NLL at 16K than 4K on the same suffix. Higher linked exact and single-key net
fractions are better.

The [factorial sampler](../factorial_dev/effects.py) uses 10,000 common paired draws across
all six screens. Natural scores share draws across lengths for 64 documents per domain, four
domains and 256 suffix tokens per document, with seed 77. Linked queries stay together by
document within eight language and task strata, four documents each. Exact counts all 512
queries equally. Each draw recomputes the linked loss denominator from sampled answer tokens
(1,999 before sampling). Single-key net uses intact minus removed exact on 20 probes per
language. Linked and probe draws each use seed 42. Percentile 95% intervals describe marginal
document uncertainty at this training seed. They cannot establish training-seed stability,
equal compute or performance beyond 16K.

Run from the repository root with a new output filename. The private reader verifies the
screen receipts and paired development records. It never loads model weights. The standard
library verifier recomputes all 84 point estimates from public aggregates and checks interval
format. Reproducing interval values requires the private paired records.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m gate_panel --private "$PRIVATE" --reports "$PRIVATE/screen/reports" --out "$NEW_JSON"
python -B -S -m gate_panel.verify "$NEW_JSON" --reports results/icml2027/screens
python -B -m pytest -q -p no:cacheprovider experiments/icml2027/gate_panel/tests
```
