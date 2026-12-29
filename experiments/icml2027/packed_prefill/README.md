# Additive lexical prefill

This isolated CPU prototype builds the initial native [S17 carry](../architecture/network.py) from generated, aligned IDs. It keeps the original 4,096-token cuts, rotations, encoder and chronological FP32 scan. The returned state supports the original read, generation and branch APIs. No serving, evaluation or training path imports this package.

## Example

Use a stock eval-mode additive S17 research model with lexical retrieval, no router supervision, surviving correction, local H/L, the 64-wide copy head, adjusted attention and the four-pass diffusion decoder. The prototype requires one CPU thread, FP32 weights, no hooks, and FP32 execution or BF16 autocast with its cache disabled. Use 1–8 rows, each a positive multiple of 32 positions up to 16,384 within the model cap. Seeds may be one integer or one per row. This clean path does not sample.

```python
import torch
from architecture import build_model, preset
from packed_prefill import prefill

torch.set_num_threads(1)
m = build_model(preset("tiny", retrieval="lexical", supervision="none", copy_dim=64)).eval()
ids = torch.arange(8224).view(1, -1) % m.cfg.text_vocab
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    state, counts = prefill(m, ids, seeds=42)
    assert [x.size(1) for x in state.keys.chunks] == [512, 2]
    assert counts["index_reuses"] == 2
    first, _, pages, mass = m.predict(state, generate=False)
```

## What becomes private

[Model.commit](../architecture/network.py) sees a call-local builder. [Private bindings](../confirmation_training/binding.py) keep the original preparation, page construction and lexical validation code. No module globals change. Only the final ordinary `Carry` and a dictionary of integer counts leave the call. There is no input state, training graph, partial publication, query, diagnostic hook or resumable builder. Use a stable model and inputs for the duration of the call. Concurrent changes, custom dispatch, edited implementations and direct use of private helpers are unsupported.

* [Additive scan](../architecture/memory.py) uses the same `advance` with the same incoming full state, operation order and two cloned endpoints. A local clean commit skips retrieval. It can omit the concatenation of the old query states. Native encoder history, page means and shared matrix writes remain.
* [Archive](../architecture/archive.py) group lengths follow the native bit-length merge rule using only page counts. Under the default policy, each K, V and int32 ID group gets its final backing store on its first write. Each piece copies into the next disjoint range. Only written prefixes appear in intermediate page views. The final page groups, order, dtypes and logical values are preserved. Strides and backing storage can differ. Zero-width route chunks follow the original path.
* [Lexical insertion](../architecture/lexical.py) still sorts events, handles duplicates, gathers predecessors and performs the same integer maximum updates. The first segment creates a fresh posting table. For later segments a one-use adapter first requires a separate predecessor gather, then transfers the private table at the native clone site and expires. The previous private carry therefore ceases to be an immutable snapshot. This substitution is specific to a single owner, skipped queries and the current gather-before-clone protocol. It is unsafe for caller-owned states, visible forks or checkpoint replay.

## Interpreting counts

The builder checks the page copies, table transfers, table size and omitted old-state extent against [integer accounting](layout.py). The dictionary reports page and segment counts per row and logical bytes across the batch. `net_copy_bytes_saved` is native archive concatenation plus table clones plus old-state concatenation, minus all new archive copies. It can be negative for short prefixes. Initial table allocation, incoming K/V production, gather and scatter operations, normalization, general model arithmetic and allocator behavior lie outside this difference.

The following **integer projections** describe one full prefill of 524,288 positions, batch eight, BF16 K/V. The CPU interface does not execute this shape. Values are cumulative destination MiB and cannot establish peak memory, bandwidth or speed.

| Shape | Native archive concatenations | New archive copies | Index clones avoided | Old-state copies avoided | Net reduction |
|---|---:|---:|---:|---:|---:|
| 200M | 14,448 | 2,064 | 6,096 | 8,320 | 26,800 |
| 1B | 28,784 | 4,112 | 6,096 | 16,640 | 47,408 |

These counts cover one shared research archive. [Independent AR controls](../cache_lifetime/README.md) retain layer-specific caches. [Lexical copy-on-write](../lexical_cow/README.md) targets immutable incremental decoding. This package addresses initial prefill only. Any hardware comparison would need its own review, device checks, paired numerical evidence and synchronized timings.

## Measured operator writes on generated inputs

The [observer](observe.py) matched 20 CPU fixtures in two precisions on ten batch and span combinations. It records four kinds of destinations at their actual ATen calls, separately from the builder's counters. Each optimized carry matched the unmodified model bit for bit, including the posting table, shared state, archive contents, chunk boundaries and encoder histories. A separate [field-by-field oracle](tests/test_oracle.py) verifies selected pages, logits, generation and branches. No training checkpoint enters the measurement.

The [first receipt](operations.json) showed a short-prefix regression in copy traffic. The default `single="copy"` writes even a group that is already complete on arrival. Two [follow-up conditions](singletons.json) change the treatment of final single-piece groups only. With `single="compact"` the original keys and int32 IDs stay in place. Values are copied because their views still hold the larger packed K/V projection. With `single="native"` all three fields retain their original backing. Neither condition reuses caller-owned mutable memory. The direct keys and values are model outputs, and converting the caller's int64 tokens into int32 page IDs creates separate storage. No older state is accepted as input.

| Batch one, KiB | Saved with copy | Saved with compact | Saved with native singletons | Compact backing | Native backing |
|---|---:|---:|---:|---:|---:|
| 4,096 FP32 | −384 | −112 | 144 | 528 | 784 |
| 4,096 BF16 | −128 | 16 | 144 | 272 | 400 |
| 8,256 BF16 | 12,574 | 12,576.25 | 12,578.25 | 548.25 | 550.25 |
| 16,128 BF16 | 18,472 | 18,751 | 18,999 | 1,071 | 1,319 |
| 16,384 BF16 | 20,096 | 20,096 | 20,096 | 1,088 | 1,088 |

The first three columns report reductions in destination writes relative to the stock model. Negative values mean more writes. Backing counts unique K, V and token-ID storage at the final return only, including unreachable bytes within a live storage. The default copy policy and compact policy have equal backing in this grid. A full 16K request merges every piece, so all three treatments agree. At that length the largest saving came from avoiding three 6 MiB posting table clones. At 4K the native-singleton condition saved writes while keeping 128 KiB more BF16 storage than the compact policy. Copy traffic and live memory answer different questions.

The 20 native and copy comparisons, and 40 additional singleton comparisons, each reproduced on a second run. A [standard-library check](tests/test_evidence.py) also reconciles logged counts, the four-site total, and unique storage sizes. The measurements apply to the original tiny fixture with two K/V heads and eight channels per head. The interval between a large GPU allocation and its release and all H100 timings remain unmeasured.

## Checks from the repository root

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q --import-mode=importlib experiments/icml2027/packed_prefill/tests
python -S -m unittest packed_prefill.tests.test_evidence packed_prefill.tests.test_layout
out=$(mktemp -d)
python -m packed_prefill.observe --out "$out/operations.json"
python -m packed_prefill.observe --singletons --out "$out/singletons.json"
cmp "$out/operations.json" experiments/icml2027/packed_prefill/operations.json
cmp "$out/singletons.json" experiments/icml2027/packed_prefill/singletons.json
```
