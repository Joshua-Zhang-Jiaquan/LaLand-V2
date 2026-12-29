# Reuse the same 48 historical slots during block decoding

The sparse and hybrid controls can reuse historical keys and values **across the 32 individual decoding steps in one block**. The neural computation, causal mask and hybrid correction still run at every step. We tested a staged gather on every append and a staged gather with reuse, using the same short CPU prompts as the [native and resident reference implementations](../resident_cache/README.md). No accelerator or external storage device was used.

The [24 cases](evidence.json) cover both controls, one or two staged layers, three batch and span combinations and independent full and served requests. Each trajectory digest matched the resident and native reference. The 12 served cases also ran a direct no-reuse comparison. Two fresh processes produced the same receipt. A separate [reconstruction](tests/test_evidence.py) checks the byte ledger and references.

## Traffic and storage

Below, both of the tiny model's layers use the staged gather. Sparse and hybrid results agreed. Values count old K/V page bytes selected from the history outside the current append. The decode columns cover the 256 generated positions that follow a prompt of length span minus 256. The reduction includes prompt reads. It excludes writes, current-chunk reads, padding, extra bank copies, indexing, attention and compute.

| Span | Batch | Prompt | Decode without reuse | Decode with reuse | Total old reads saved | Extra retained bank bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 1 | 51,200 | 1,572,864 | 49,152 | 93.82% | 6,240 |
| 2,048 | 8 | 346,112 | 12,582,912 | 393,216 | 94.28% | 49,920 |
| 16,384 | 1 | 1,089,536 | 1,572,864 | 49,152 | 57.23% | 6,240 |

The 32-fold reduction in selected old-page payload holds for **decode only**. We observed the one-token calls issue the same requests 32 times with reuse disabled. At 16K, batch one, reusing a bank changes old reads from 2,662,400 to 1,138,688 bytes across the entire request. Both paths wrote the same 2,097,152 history bytes. The reusable version also copied 49,152 bytes of K/V and 768 bytes of IDs into private banks across eight generated blocks. The extra live bank at a single step held 6,240 bytes. Full prefill has no one-token extensions and saves no reads through reuse.

## What is shared

Each staged layer writes its K and V into separate request-local buffers. On a fresh read, [gather](gather.py) selects only requested rows from the prior prefix, takes requests for newly committed pages from the current writer and masks invalid IDs. Page order and repeated IDs are preserved. The visible end of the prior state cannot move when a later state appends. For an open 32-token block, [the adapter](reader.py) clones only the last bank and its IDs, preserving the prior layer state for forks. It reuses this bank only when a continuation matches its IDs and visible extent. The attention computation and both controls' original serving loops are unchanged. No hidden-state, output or token result is cached.

The measurement uses separate logical histories within a single CPU address space. It counts the payload of reads. Physical transfers are unmeasured. A packed gather, branching copies or workspace can increase temporary memory. The full archive still grows linearly with context. Real offload would require an independent review of device placement, ID and payload transfer, pinned buffers, synchronization, numerical parity, peak host and device use and timed serving. The dense control needs a different design.

## What would a 1B split require?

The [integer calculation](capacity.py) assigns 22 of 36 layers to an external history at 1B. At batch eight and 524,288 positions, the resident K/V history would be 56 GiB and the external history 88 GiB. Over one complete request, writing them costs that much payload again in their respective destinations. The 4,096-position prefill chunks can use current writer pages directly. Each block can still request two earlier pages, with the first block of each later chunk also requesting one old recent page.

* A full prefill could request up to 87.654 GiB of old external K/V data. The separate served prompt bound is 87.611 GiB.
* The following 256 generated tokens could request up to 66 MiB with reuse or 2,112 MiB when fetching again on every step. These bounds allow three old pages per row on every decoded block. Actual selections can include empty slots.
* Even a single active all-layer bank adds 13.5 MiB of K/V, before storing IDs. These are component sizes. Workspace, transient overlaps and all other tensors are outside this estimate.

There is no 524K execution or H100 readiness claim. The budget example depends on the predeclared 4,096 segmentation and the unchanged controls.

## Reproduction

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -S -m unittest page_staging.tests.test_evidence page_staging.tests.test_capacity
python -m page_staging.capacity
python -m pytest -q --import-mode=importlib experiments/icml2027/page_staging/tests
out=$(mktemp -d)
python -m page_staging.audit --out "$out/a.json"
python -m page_staging.audit --out "$out/b.json"
cmp "$out/a.json" "$out/b.json"
sha256sum "$out/a.json"
```

The [design](DESIGN.md) fixes the workloads. The receipt is tied to the [resident evidence](../resident_cache/evidence.json) and the same framework and CPU behavior. The output SHA-256 was `d4e8a4eced7efd0c9b4b40c9f77b7bda5b45a68016b6114d36b802bbe6104adb`.
