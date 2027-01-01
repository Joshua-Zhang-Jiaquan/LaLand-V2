# D2 decoder replay at 131,072 positions on eight H100s

[Registration](../graph_device/DESIGN.md) · [Control](../stable_device/TABLES.md)

Generated inputs use seed 42, a fresh student and a fresh frozen teacher. Here n is the earlier state_device candidate and c adds decoder replay. Each r restores the first update and repeats the second. Arithmetic runs include gradient snapshots.

| Check | Within limits | Exact tensors | Exact scalars | Max tensor error | Tensor error / limit | Scalar error / limit |
|---|---|---|---|---:|---:|---:|
| nr vs n2 | yes | yes | yes | 0 | 0 | 0 |
| c1 vs n1 | yes | yes | yes | 0 | 0 | 0 |
| c2 vs n2 | yes | yes | yes | 0 | 0 | 0 |
| cr vs n2 | yes | yes | yes | 0 | 0 | 0 |
| cr vs c2 | yes | yes | yes | 0 | 0 | 0 |

| Update | Objective | Historical metrics exact | Full update exact | Reserved GiB | Board estimate |
|---|---:|---|---|---:|---:|
| n1 | 12.37296676 | yes | yes | 17.88 | 24.51% |
| n2 | 12.37185624 | yes | yes | 19.25 | 26.24% |
| nr | 12.37185624 | yes | yes | 19.39 | 26.41% |
| c1 | 12.37296676 | yes | yes | 18.40 | 25.20% |
| c2 | 12.37185624 | yes | yes | 19.91 | 27.11% |
| cr | 12.37185624 | yes | yes | 19.99 | 27.21% |

Historical comparisons use c1, c2 and cr of the earlier release. Full records include all eight local gradients and synchronized inventories before and after clipping, weights, moments and input commitments.

Initialization, steps, recipe and software match — yes.

Generated measurements earn zero training credit. They establish no language quality gain, 10B readiness or speed at another width.

Timing prefix match — yes. Memory limits passed — yes.

Timing setup match — yes. Exact input commitments 120/120 and metric records 120/120. State agreement at updates 1 yes, 2 yes, 120 yes.

## Measured rates

The fresh teacher is included. After 20 warmups, each clock covers 100 updates of 2,097,152 positions. Synchronized time uses the maximum across eight ranks. Wall time also includes work between updates.

| Clock | Control positions/s [95%] | Replay positions/s [95%] | Control s/update | Replay s/update | Replay minus control s/update | Rate ratio |
|---|---:|---:|---:|---:|---:|---:|
| Synchronized | 78,518.1 [78,469.5, 78,565.5] | 137,632.9 [137,445.5, 137,845.1] | 26.7091 | 15.2373 | -11.4719 | 1.7529× |
| Wall | 78,403.9 [78,354.6, 78,452.6] | 137,288.6 [137,106.0, 137,495.0] | 26.7481 | 15.2755 | -11.4726 | 1.7510× |

Within-run intervals resample ten consecutive ten-update blocks. These separate allocations may differ in host load, temperature and clocks. The ratio is descriptive and has no between-allocation uncertainty estimate.

Replay changed synchronized throughput by **+75.29%**. The replay point estimate is +6,074.9 positions/s relative to the 131,558 zero-overhead four-student reference at 131K. The 169,454 uniform-rate reference also depends on the unmeasured 262K width.

| Path | Window | Allocated GiB | Reserved GiB | Board estimate GiB | Board use |
|---|---|---:|---:|---:|---:|
| Control | All 120 | 17.90 | 18.31 | 19.82 | 25.03% |
| Control | Measured 100 | 17.90 | 18.31 | 19.82 | 25.03% |
| Replay | All 120 | 11.59 | 19.07 | 20.61 | 26.03% |
| Replay | Measured 100 | 11.59 | 19.07 | 20.61 | 26.03% |

Update peaks can miss transient setup allocations. Board use is estimated.

## Input SHA-256 digests

- Replay arithmetic `c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b`
- Control arithmetic `0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668`
- Replay timing `559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1`
- Control timing `dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0`
- Agreement projection `21f46e8a33b4473222de8f15eae74d515792c01d8f57fc86449b88dd38f6152d`
