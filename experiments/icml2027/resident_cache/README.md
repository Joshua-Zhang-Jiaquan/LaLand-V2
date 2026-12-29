# One visible prefix per append buffer

On short synthetic 16,384-position CPU requests, **dense decoding held 7.965 MiB of live K/V snapshots with the native reader and 2 MiB with the append buffer**. All three controls reduced the peak at full prefill from 3.5 to 2 MiB. Sparse and hybrid decoding already held close to one complete archive. The saving there was only 24,832 bytes. No timings or accelerator measurements enter this result.

[Design](DESIGN.md) · [Implementation](reader.py) · [Measurements](evidence.json) · [Independent reconstruction](review.py) · [Native bounds at larger sizes](../cache_lifetime/README.md)

## Evidence

The two implementations saw identical generated prompts and used identical two-layer weights, block boundaries, autocast settings and seeds. For each matched pair, a fingerprint covered every successive hidden output, last hidden state, mass statistic and available carried selection, as well as every generated ID. All 18 pairs matched. Two independent processes reproduced the entire receipt byte for byte. An interval calculation reconstructed every snapshot total in each trace from geometry alone, 2,352 append points per implementation. Separate [oracle tests](tests/test_oracle.py) checked native fields, including diagnostics, predictions, cloned visible state, partial prefixes and forks, in both FP32 and BF16.

| 16,384 positions, batch one | Native peak bytes | Append-buffer peak bytes | Reduction |
|---|---:|---:|---:|
| All three controls, full prefill | 3,670,016 | 2,097,152 | 42.86% |
| Dense, served | 8,351,616 | 2,097,152 | 74.89% |
| Sparse or hybrid, served | 2,129,792 | 2,104,960 | 1.17% |

The [audit](audit.py) also runs 2,048 positions at batches one and eight. The 2K examples use a shortened first split of 1,024 positions to force overlap. The 16K cases use the standard 4,096 splits. A served request prefilled all but 256 positions and then generated exactly 256 tokens, independently of the full pass. At each return of a causal extension the observer holds weak tensor references and counts each live backing storage once, including the earlier caller context. The measurement covers K/V histories and partial blocks only. It excludes ephemeral work inside the layer, index, weights, hybrid state and allocator overhead. Neither this measurement nor the byte reduction estimates total peak process memory.

## Why the results differ

A new dense extension normally materializes the whole prefix again. Its caller can still hold the prompt, block entry and previous token. Sparse and hybrid systems already share most of their history across decoding steps. Their native full-prefill merge still creates a second version, and their decode may retain both a new merged chunk and its immediate predecessor. The new storage removes both kinds of whole-history overlap. A sparse partial block is deliberately left untouched. At the peak, 30 and 31 extra retained positions explain the residual 7,808 bytes for these 128-byte positions.

The [storage](storage.py) reserves a whole request on first write. Appending through a previously saved prefix after a sibling has advanced the frontier requires an independent allocation and a copy of exactly the visible bytes. Returned states are read-only by contract. The adapter is for an unmodified, unhooked CPU model in evaluation mode, under one thread, with a fixed precision per request and a capacity of at most 16,384 positions. The timing protocol and stock readers are unchanged. A full 1B batch-eight cache would still require 144 GiB of BF16 K/V at 524,288, beyond one 80 GiB board. No full-size or long-context request was run.

## Reproduction

Run in the research environment with generated inputs. The frozen evidence uses the framework version recorded in the receipt. The native and new readers must match within a run. Floating-point trajectories need not be identical on another CPU or framework build. The independent ledger check uses only the Python standard library.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m resident_cache.review
python -m pytest -q --import-mode=importlib experiments/icml2027/resident_cache/tests
out=$(mktemp -d)
python -m resident_cache.audit --out "$out/a.json"
python -m resident_cache.audit --out "$out/b.json"
cmp "$out/a.json" "$out/b.json"
sha256sum "$out/a.json"
```

Receipt SHA-256 `d711f974f9297c2759b4e8b3ed2b28c0c59259b51635a78876b3af40c7b2edcf`.
