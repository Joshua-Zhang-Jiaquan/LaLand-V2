# Serving full-cache controls in smaller groups

The [registered design](DESIGN.md) assigns the eight ordered requests to four replicas with two rows each. **All 13,824 generated IDs matched the native outputs** in the [short CPU experiment](evidence.json). This compares a small generated model with the same model under a different storage layout. It gives no throughput estimate, long-context accuracy, trained-model score or assurance of H100 fit.

## What the fixture verified

We ran the dense, sparse and hybrid controls with two layers of width 16 and two K/V heads. Each control used FP32 and BF16 autocast at batch 1 and batch 8, giving 12 cells. For each global batch, a native call returned 256 IDs per row from a 256-ID prefix. The local calls used either one row or four contiguous two-row partitions, with global row seeds. Each local call also used a distinct full 512-position prefill. The [fixture](fixture.py) runs sequentially with a single thread and shares the frozen weights on the CPU.

Both independent fixture runs produced identical receipts. Each run checked 54 response rows. The [reader](reader.py) matched the native endpoint hidden state and mass at local shape. All local IDs matched with and without the [meter](../controls/meter.py). Comparing the reassembled responses with the original full batch also yielded zero different rows. Matching generated IDs on these prompts does not establish complete logit identity or general batch invariance.

| 512 positions per request | Local batch | Precision | K/V backing bytes | Dense peak bytes | Sparse or hybrid peak bytes |
|---|---:|---|---:|---:|---:|
| One replica | 1 | FP32 | 131,072 | 131,072 | 139,008 |
| One replica | 1 | BF16 | 65,536 | 65,536 | 69,504 |
| Four replicas, per replica | 2 | FP32 | 262,144 | 262,144 | 278,016 |
| Four replicas, per replica | 2 | BF16 | 131,072 | 131,072 | 139,008 |

These are K/V storage counts from a separate metered replay. The [storage implementation](storage.py) exposes complete allocations through tuple fields. The meter deduplicates aliased views. Sparse and hybrid keep up to 31 tokens of pending K/V in addition to completed pages. Weights, the index, activations, temporary memory and allocator overhead are outside these columns. CUDA allocation and peak process memory require independent measurement.

## Reproduce

Run in a clean checkout from the repository root with the research dependencies available. Set `OUT` to a private scratch directory. The fixture takes no model or corpus files.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/replica_serving/tests
python -m replica_serving.fixture > "$OUT/replica-a.json"
python -m replica_serving.fixture > "$OUT/replica-b.json"
cmp "$OUT/replica-a.json" "$OUT/replica-b.json"
cmp "$OUT/replica-a.json" experiments/icml2027/replica_serving/evidence.json
```

All 81 [CPU tests](tests) passed. They include partial pages and branches, the full five-span integer capacity calculation and common-clock stragglers. Two further prefill cases in this suite compared every visible sparse and hybrid history tensor after four 4,096-position chunks at BF16 and local batch two. Both matched the native reader at 16,384 positions. These two cases used one tiny layer and no generation. The generated fixture uses one software build and small shapes. Different numerical libraries may change the ID comparison. Preserve any differences.

## Limits of the hardware path

[The diagnostic runner](runner.py) accepts loaded, independently approved evaluation models. It compares model configuration, full parameter and buffer fingerprints across replicas, and checks them again after the trial. The custodian still binds those weights to the named checkpoint. Keep the returned record private, including device identifiers and workload and output fingerprints. The function cannot start a job or unlock an evaluation.

Each replica uses one owning thread and one device. Each returned state supports one continuation. The reader rejects a stale or foreign state before an append. A forward failure requires discarding the current request. This diagnostic does not implement beam search or shared mutable prefixes.

The coordinator waits for all devices at the full-prefill and fresh prompt boundaries. The slowest host-visible first block in each repetition defines first return. The [accounting function](account.py) uses a common request clock and charges idle ranks through the last response. It omits group energy and power if a single board reading is unavailable. Power covers the served request. The total timed charge also includes full prefill. Separately charge warmup, metering, setup, failed attempts, idle reservations and any other scheduler time.

CUDA execution remains unqualified. Require a small hardware parity check, fused causal attention compatibility on preallocated views, validation of the actual peak per device, an approved workload and an independent cost review before relying on these measurements. Keep the [primary one-device protocol](../evaluation/SERVING.md) unchanged.
