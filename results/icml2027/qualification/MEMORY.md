# Memory and archive checks through 65,536 positions

The eight-H100 [synthetic probe](../../../experiments/icml2027/long_probe/README.md) completed all 33 checks on December 29. **25 passed and eight failed.** There were no execution errors. The scheduler charged 43 seconds on eight H100s (0.0956 H100-hours). The [recorded aggregate](memory-65k/summary.json) includes all failures, seeds, shape definitions, checks and timings. The stack used CUDA 12.9 and PyTorch 2.8.0a0. The probe ran zero training updates.

**Decision.** Keep the original archive implementation. The grouped alternative reduced peak additional allocations but increased wall time in every case. Reject the sparse gradient alternative at this checkpoint of the investigation. Keep high-contrast and adversarial cancellation in the numerical gate. A small final read error or a zero warning count alone cannot clear a gated memory implementation.

## Which updates survive subtraction?

The FP64 reference omits the selected writes and applies every forget factor. The tested implementation subtracts the surviving writes in FP32. Inputs were quantized to BF16. Each row reports the worst error across ranks and a total count over 1,024 coordinates.

| Case | Relative mass error | Relative gradient L2 error | Flagged | Result |
|---|---:|---:|---:|---|
| Additive | 2.13e−7 | 8.45e−8 | 0 | Pass |
| Initial gates | 2.16e−7 | 8.01e−8 | 0 | Pass |
| Sustained decay | 3.13e−7 | 1.52e−7 | 0 | Pass |
| High write contrast | 3.29e−4 | 9.40e−4 | 0 | Fail |
| Adversarial cancellation | 4.54 | 8.10e−4 | 512 | Fail |

The high-contrast case had a relative state error of 7.43e−4 with no flag. In the adversarial case, eight coordinates and all 1,280 query masses were nonpositive. The final absolute read errors were only 3.11e−7 and 1.17e−7 respectively. An independent positive FP32 exclusion replay passed all five forward checks. Its backward performance needs separate validation. These constructed cases give no frequency estimate for natural inputs.

## Archive operators

Grouped K/V matched the original forward and gradient values bit for bit in eight of eight cases. This comparison is against the production reduction order. The maximum difference from the separate high-precision gradient reference was 0.02763 in relative L2. Sparse K/V returned identical forward values but changed 9,625,062 gradient entries across six cases. Only batched and no-pages passed. The worst relative gradient L2 difference from the original was 0.00469 on the hot page.

| Shape | Original ms | Grouped ms | Time ratio | Original extra MiB | Grouped extra MiB |
|---|---:|---:|---:|---:|---:|
| Batched | 0.799 | 1.843 | 2.31× | 13.03 | 12.07 |
| Hot page | 22.195 | 65.600 | 2.96× | 145.53 | 113.00 |
| No pages | 4.647 | 6.934 | 1.49× | 59.05 | 51.01 |
| Prior | 7.251 | 25.589 | 3.53× | 125.04 | 101.01 |
| Repeated | 3.850 | 13.270 | 3.45× | 59.05 | 51.01 |
| Replay | 262.183 | 576.412 | 2.20× | 184.01 | 132.00 |
| Shared | 18.956 | 64.616 | 3.41× | 145.53 | 113.00 |
| Wide | 19.571 | 64.327 | 3.29× | 291.03 | 226.00 |

After two warmups each timing is the median of five slowest-rank wall times for the archive operator alone. The extra allocation is the peak above the resident inputs. Grouping saved 7.4% to 28.3% of this increment. The measurement excludes the rest of the model.

## Causality and dense bias

Both tiny prefix checks gave zero prediction and route discrepancies. At 4,096 × 8,192 and 128 × 65,536 the native bias constructor conflicted with the observer on all eight ranks. The [scoped constructor](../../../experiments/icml2027/long_training/policy.py) passed both registered tolerances. Future influence was zero in the probe. Gradient comparisons were within tolerance with a maximum relative difference of 3.44e−5. Neither was bitwise identical.

## Verify the aggregate

Run from the repository root with the source identity from the registered release and the result digest read from the independent worker log.

```bash
python -I -B "$PWD/experiments/icml2027/long_probe/qualify.py" \
  --source-sha256 3fecb7321017d9a82e108bb7b927a98400675326d02623a5ed27b258f136078a \
  --verify-summary "$PWD/results/icml2027/qualification/memory-65k/summary.json" \
  --summary-sha256 288b9ecd0a2ee861eb9df8c7532bc5215e54e5a7314fc7e2ab0a736d533ff1c2
```

## CPU follow-up

The [selective grouping study](../../../experiments/icml2027/fixed_adjoint/README.md) found that compacting isolated leaf gradients understated the peak with actual nonleaf projections. Selectively grouping archive chunks spanning at least eight cuts gave 5.209 MiB compared with 7.039 MiB in a 128-cut CPU projection fixture. It was still 6–12% slower than native on three 16-cut fixtures. A direct index substitution changed 86,323 derivatives and is excluded. None of these CPU alternatives has passed a corresponding H100 deployment check.

## Excluding selected writes without subtraction

A [CPU range-scan prototype](../../../experiments/icml2027/positive_scan/README.md) partitions the committed prefix at each exact page, applies its forget factor and omits its write. In the 47 synthetic comparisons this removed 1,280 nonpositive query masses in the gated opposed-key fixtures. Under high write contrast the maximum relative query mass error fell from 4.69e−4 to 6.33e−7. Relative K/V gradient error for a mean-state probe fell from 1.46e−3 to 1.96e−7. The largest mixed-read absolute error across cases remained about 5.03e−7 on both paths. The additive control's mass error increased slightly.

The numerical comparisons use short artificial page histories and separate CPU reduction orders. A [narrow depth fixture](../../../experiments/icml2027/positive_scan/depth.json) spans 4,096 pages using matrices of shape 2 × 3. At full width with two K/V heads, storing all gated nodes would cost 4,224 MiB per 524K row before their adjoints or model activations. These results support the method as a numerical reference. Neither long-context accuracy nor hardware suitability follows. The registered implementation stays fixed.

## Reusing completed chunk summaries

The [streamed CPU reference](../../../experiments/icml2027/positive_online/README.md) preserves completed 16-page chunks across appends and recomputes local contributions in the affected chunks. It reproduced the positive masses on the same 47 synthetic fixtures. Maximum mixed-read absolute error remained about 5.03e−7 on both paths. The [4,096-page check](../../../experiments/icml2027/positive_online/depth.json) used 35 appends and a reduced head width of four. The largest per-input relative gradient error was 1.58e−7. Neither study ran a language model on a long document.

For two 64-wide heads at the projected 524K shape, the summary payload fell from 4,224 to 263.94 MiB per row. K/V and gates would add 320 MiB. A query may recontract as many as 45 pages. At width 64, the prototype took 2.80–5.21 times the CPU time of the native path in the [synthetic timing runs](../../../experiments/icml2027/positive_online/timing.json). The initial timing harness passed the wrong carry before correction and rerun. Retain this version for numerical comparisons. The additional work and storage remain obstacles for training.

## Can batching close the gap to native subtraction?

The [batched CPU reader](../../../experiments/icml2027/positive_tile/README.md) keeps the same positive background and exact pages. It grouped requests within a row and retained chronological forget factors on omitted writes. Across 24 synthetic cases the median ratio of batched to prior positive time was 0.719 in one run and 0.700 in the other. Both runs improved on the earlier implementation in every case. The new reader still needed 2.035 and 2.110 times the native subtraction time. Factoring the last chunk into reusable page matrices improved on batching in both runs on only 11 of 24 cases.

Both alternatives met the numerical bounds in all 47 synthetic stress cases. The longest measured inputs here were 4,096 positions. The 524K comparison counted only projected operations from page indices. These CPU results leave the eight H100 failures above unresolved. No trained checkpoint or sealed case was opened.

## Selective positive replay

The [mass-based repair](../../../experiments/icml2027/mass_replay/README.md) used native subtraction before deciding whether to rebuild the linear result. It triggered on 23 of the 47 stress cases. The maximum relative mass error was 1.65e−6 with zero nonpositive query masses. With uniform keys and a very large excluded value, the guard still missed a value error of 24. This limits what a mass-only diagnostic can certify.

Across 24 ordinary CPU cases, selective repair took 0.595 / 0.583 times the batched positive time and 1.208 / 1.196 times native subtraction. Frequent alarms made it slower than either alternative. It retained the native backward graph. The largest saved storage in the ordinary panel reached 53.71 MiB versus 0.84 MiB for the always-positive path. No replacement has cleared the hardware and accuracy checks.

## Follow-up on the two subtraction failures

The [December 30 CPU study](../../../experiments/icml2027/wide_scan/README.md) compared higher precision in the state alone and in both the state and page contractions. Both passed the short synthetic checks. A random probe exposed an additional key-gradient discrepancy when the page contractions stayed in FP32. Both wider readers used more median CPU time and retained more median storage than the original. The H100 results above stand unchanged.
