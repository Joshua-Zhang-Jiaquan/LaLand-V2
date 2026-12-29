# Prepared BF16 inference reader

This CPU qualification compares the frozen research model, the [earlier output-only cache](../resource_audit/reuse.py) and an isolated replica with preconverted weights. The replica removes repeated projection-weight casts while keeping the original computation graph for forward inference. The model still performs each vocabulary product, pointer mixture, reveal, route selection and clean commit in native order.

**Recommendation.** Keep the optimization opt-in. All paired synthetic outputs matched bitwise. Setup and additional storage can outweigh the savings, especially for a single score or a short diffusion request. CPU timing cannot establish an H100 speedup.

## What changes

[prepared](replica.py) creates a request-local copy of the native reader. It memoizes cloned tensors before copying the module tree, so there is no temporary second full FP32 model. Each eligible weight has one BF16 storage and each remaining parameter or buffer has an independent FP32 storage.

* Every native linear weight and bias is converted to BF16 once, including input, encoder, gate projections, router, state cells, body and pointer. Time embeddings, norms, non-linear gate parameters, offsets, positions, hash planes and teacher bases retain FP32.
* One BF16 table includes text, padding and mask entries. In the frozen model, a token embedding goes directly into an autocast linear projection. Preconverting the table produces the same input to that projection. Its text prefix supplies the tied vocabulary output. The input projection and transposed output reduction still share the same matrix.
* Repeated references to one Parameter preserve identity. Different Parameters sharing storage, mixed-precision ties, incompatible layouts, non-versioned inference parameters, custom hooks and training-mode modules are rejected. This package is specific to the frozen model and its current embedding usage.
* The native forward methods own all numeric work. The wrapper keeps rotary positions, prefixes, state noise, per-row RNG, sampling, hidden states, lexical and learned retrieval, exclusion coefficients, pointer support and commitment schedule unchanged. AR and diffusion still perform 33 and five output calls per aligned generated block, respectively. No GEMM, reveal or stochastic sample is removed.

Preparation needs ordinary FP32 parameters created outside inference mode. Inside the context, use CPU BF16 autocast with its cache disabled. The source must stay in eval mode. Each public inference operation checks its thread and source signature, including module and tensor identity, version, storage pointer, shape, strides and gradient flags. A detected source change expires the reader. The wrapper checks the source at operation boundaries. Concurrent modifications, untracked writes through external aliases, private-field mutation, global hooks and changed implementations are unsupported. No training forward, optimizer, state export or mutation methods are exposed. Normal exit and exceptions release the replica. Returned prefix carries work with the native model when the source weights remain unchanged.

```python
import torch
from architecture import build_model, preset
from evaluation import inference
from prepared_inference import prepared

m = build_model(preset("tiny", retrieval="lexical", supervision="none")).eval()
prompt = torch.arange(64, dtype=torch.long)[None]
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    prefix = inference.prefill(m, prompt)
    with prepared(m) as reader:
        first, tokens, pages, diagnostics, carry = inference.read(reader, prefix, generate=True)
    following = m.predict(carry, seed=91, return_state=True)
```

The original and prepared paths can also start directly at prefill. The code has no production dispatch option. The [tests](tests/test_prepared.py) cover direct prefill, native-to-prepared and prepared-to-native boundaries, seeded greedy and stochastic decoding, score-only calls, partial prompts, a 4,096-token split, strict continuation NLL, multiple-choice scores, copy and memory interventions, tie handling and stale-weight rejection. One regression deliberately fails during a request and compares the next ordinary synthetic training gradients against an untouched model.

## Evidence and scope

The [deterministic receipt](receipt.json) uses source fingerprinting of the frozen research architecture, baseline model, inference and earlier cost references. Four batch-two tiny traces commit 96 synthetic positions and generate 64 more. In each trace the native, output-only and prepared paths agreed bit-for-bit on every returned tensor, including logits, generated IDs, selected pages and successive carries. Global RNG states matched. The trace counted zero further FP32 parameter-to-BF16 conversions during prepared execution. Activation conversions remained. The observed decrease in those conversions equals the number of token-embedding input elements over all clean writes and decoder passes.

The separate [head check](head_receipt.json) used a synthetic **248,320 × 256** table, 248,070 visible vocabulary entries, two tied-value rows and a 32-wide hidden stack. All 496,140 logits and the embedding outputs including the mask entry matched bitwise. This isolated test exercises production vocabulary dimensions with tiny remaining layers. It peaked at 939,148 KiB RSS on the test host.

### Physical parameter storage

The audit sums unique tensor storage lengths on CPU and checks them against parameter metadata. The following 200M and 1B estimates use only meta-device construction of the gated lexical H/L variants with 64-wide pointers. No full model was allocated. The source remains resident throughout preparation.

| Preset | FP32 source bytes | Output-only extra bytes | Full replica extra bytes |
|---|---:|---:|---:|
| 200M | 800,075,908 | 127,339,520 | 400,205,698 |
| 1B | 4,053,614,724 | 255,596,544 | 2,027,269,250 |

With E distinct preconverted values and F remaining FP32 values, replica storage is 2E + 4F bytes. The source still costs 4(E + F). Each concurrent independent request may allocate another replica. Allocator overhead, Python metadata, activations, logs, archive and operator scratch are additional.

### Cumulative conversion outputs

These are logical BF16 **parameter conversion output GiB** for one batch-one request at 16,384 total positions, including a 16,128-position prefill and 256 generated positions. The [shape calculator](../resource_audit/budget.py) counts invocations. No device traffic or peak allocation is inferred from their sum.

| Shape and decoder | Native | Output-only cache | Full replica including setup |
|---|---:|---:|---:|
| 200M diffusion | 9.149 | 4.524 | 0.372 |
| 200M AR | 50.975 | 19.785 | 0.372 |
| 1B diffusion | 43.865 | 34.582 | 1.887 |
| 1B AR | 260.307 | 197.701 | 1.887 |

An empty-history single score at 200M produces 0.188 GiB of native conversion outputs versus 0.372 GiB up front with the full replica. A standalone 4,096-position local prefill produces 0.184 GiB natively. The receipt counts eager output-only setup even if that prefill never invokes the head. Wider aligned batches amortize a single matrix conversion across rows. The replica prepares even unused matrices and the padding portion of the table. Its FP32 copy cost is outside this BF16-only column.

## Paired CPU observations

The [benchmark](benchmark.py) uses one CPU thread and random weights, a lexical gated reader with a copy head, 128 prompt positions and 64 generated positions. It verifies outputs on each repetition. Each method runs in every ordering of the three methods after warmup. The six samples are noisy, especially on the deeper stack. Numbers below are median wall milliseconds including setup, execution and release.

| Synthetic reader | Native | Output-only | Full replica |
|---|---:|---:|---:|
| [2 + 2 layers, width 64](cpu_observation.json), AR | 351.07 | 229.22 | 230.68 |
| 2 + 2 layers, width 64, diffusion | 83.35 | 61.67 | 68.66 |
| [20 + 8 layers, width 160](cpu_quarter_width.json), AR | 1,221.39 | 1,009.57 | 963.20 |
| 20 + 8 layers, width 160, diffusion | 359.29 | 320.25 | 382.85 |

The first shape emphasizes the output table with 32,768 text rows and 128 embedding dimensions. The second keeps the 200M layer and head counts with quarter-width linear dimensions, 62,018 text rows and 64 embedding dimensions. The results include unfavorable comparisons. The table-only cache had lower cold medians than the replica in three of four generation cells. The full replica also had higher cold medians than native in every isolated single-score cell. Hardware-specific preparation, memory headroom, autocast semantics and stability on repeatedly reused models need separate qualification. The results do not authorize deployment.

## Reproduce

Use the integrated project root with the frozen research model and the resource audit available. The optional full-vocabulary process checks host anonymous memory twice and exits if it exceeds 10 GiB. It also checks its own peak and temporarily limits its own extra virtual allocation. The ordinary suite never allocates the production-size table.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/prepared_inference/tests
python -m prepared_inference.audit | cmp - experiments/icml2027/prepared_inference/receipt.json
python -m prepared_inference.head_check | cmp - experiments/icml2027/prepared_inference/head_receipt.json
python -m prepared_inference.benchmark
python -m prepared_inference.benchmark --quarter-width
```
