# Four replicas for the full-cache comparison

**Supplementary serving diagnostic.** The [primary serving protocol](../evaluation/SERVING.md) still requires a single GPU. An unavailable cell remains unavailable. Preserve the original 1.30 time gate, scaling requirement, workload, and evidence code. A pass here cannot replace a missing cell or approve advancement. This study makes no job request and opens no held-out cases.

## Why this is worth testing

The dense, sparse and hybrid controls retain clean keys and values at every layer. At 524,288 positions with eight simultaneous requests, the 1B control needs [144 GiB for those persistent tensors](../cache_lifetime/README.md). No allocator improvement fits that payload on an 80 GiB H100. The smaller control can exceed memory while joining partial caches even with just 56 GiB of final payload. The research model has a different memory layout.

Partition eight requests into four ordered pairs. One model replica holds each pair. Use preallocated per-request append buffers for the three full-cache controls. Leave the research model's shared archive and the window and linear controls alone. Do not evict history, compress the contents or partition an individual request across replicas. For BF16 K and V the final capacity on one device is

```text
2 streams × 2 bytes × local batch × span × layers × K/V heads × head width
```

| Model | One row at 524,288 | Two rows | Four rows | Eight rows |
|---|---:|---:|---:|---:|
| 200M | 7 GiB | 14 GiB | 28 GiB | 56 GiB |
| 1B | 18 GiB | 36 GiB | 72 GiB | 144 GiB |

The two-row choice leaves more room for weights, index, projections, temporary buffers and allocator overhead than a four-row split. These are payload estimates only. Actual capacity, fused kernel support, time and power need hardware measurements. Multiplying device count can make a model slower or more expensive to serve.

## Comparisons before any hardware timing

1. Use short generated sequences only. Pair native and preallocated runs at identical local batch, geometry, precision and 4,096-token prefill cuts. Check causal boundaries, partial blocks and newly completed pages. Test both ordinary FP32 and BF16 autocast on CPU. Require equal outputs within shape. Reject stale or foreign continuations without modifying the visible state.
2. Use identical global row order, weights, seeds and prompts. Each row `i` uses `(seed + i * 1000003) % 2**32`. Reassemble by global row. Check 32-token block returns, exactly 256 generated IDs without EOS stopping and separate metered replay parity. Verify that storage counts include all preallocated K/V tensors exactly once per device.
3. Report any differences between a monolithic eight-row call and four two-row calls separately. Kernel and numerical changes across batch shapes can affect generation. Even agreement on a CPU fixture cannot establish equality on hardware.
4. Simulate heterogeneous completion times. Check the common start, all-replica completion, per-group ratios, row order and cost with adversarial examples. Reject partial or inconsistent worker reports. Never treat CPU fixture timings as GPU evidence.

## Matched hardware protocol

Before measuring on devices, independently approve both checkpoints, a sealed identical workload and global order, matched hardware, software and precision, an allocator trial and a through-generation parity test. Keep the existing 32-H100 project cap, scheduler verification and accounting. No test case is authorized by this proposal.

Use one dedicated device at batch one and the same four distinct H100s at batch eight for every model at a fixed batch size. Reuse this placement at 16,384, 65,536, 131,072, 262,144 and 524,288. Match replica count, input cuts, software and precision across every comparison. Require one warmup and five recorded repetitions plus a separate metered replay. Pre-stage inputs. Synchronize all devices at each phase boundary.

* Time a fresh full prefill of `N` and discard its state. In a separate request time fresh prompt prefill of `N − 256` then continuation through the last ID. Charge wall time through the slowest replica. For the first block record when all replicas have first returned a complete block to the host. Network delivery is outside scope.
* Retain raw group samples privately. Compute medians and 95th percentiles over those samples. For cost multiply total wall time by the participating device count and divide by all generated IDs or all correct responses over those requests. A zero correct count has no finite cost per success. Include idle ranks. Track actual scheduler hours independently, including any reserved devices outside the replica group, profiles and failed attempts.
* Report per-device peak allocated and reserved memory, process RSS and available energy. Credit group power measurements only with all distinct device identities and valid synchronized energy deltas. Count index and copy work separately. A deployment failure, divergent replay or missing rank invalidates the comparison.
* Compare like placements only. Interpret timing and scaling as descriptive. Withhold single-GPU and long-recall claims even when every supplementary cell passes.
