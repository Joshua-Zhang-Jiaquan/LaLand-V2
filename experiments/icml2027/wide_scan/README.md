# Does widening the scan repair cancellation?

[Prior H100 results](../../../results/icml2027/qualification/MEMORY.md) · [Design before measurement](DESIGN.md) · [Implementation tested](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/9ac9923bb88c8fb327ad95008efe47ffa8b5bdba7e1f5449ae366c099ed6590d) · [Numerical evidence](evidence/stress.json) · [Scalar analysis](evidence/scalar.json) · [Timing A](evidence/timing-a.json) · [Timing B](evidence/timing-b.json)

**Higher precision passed the four registered CPU checks, but the choice of gradient probe matters.** A mean over K and V hid a larger discrepancy in the key gradient under a random linear probe. Keep the wider implementations as numerical comparisons. The [positive batched reader](../positive_tile/README.md) remains the CPU reference for explicitly excluding writes. No training or serving implementation changed.

## What we measured

Both variants reuse the original recurrence and keep all decay factors. They exclude the latest page before correction, reconstruct each older page independently, subtract its surviving contribution and return an FP32 state to the same mixed reader. All scan states, prefix logs, coefficients and the subtraction use FP64. The **state** variant keeps the original FP32 page features and contractions. The **pages** variant widens those too, including the internal K/V archive, and casts the exact lanes back to their input dtype. This distinction matters for both accuracy and memory.

The [47 generated inputs](../positive_online/numerical.json) cover additive, forget-only, write-only and combined gates, opposing keys, low writes, distant selections and strong decay. The input K/V were quantized to BF16 and promoted to FP32. Each of 188 final reads used one of two precision choices and either a single cut or successive two-page cuts. We verified exact contents, masks, counts, padding and later-page gradient isolation. The numerical comparison to [direct FP64 omission](../numerics/exclusion.py) uses the final read of each fixture. Each final read contains 160 queries. The same input was used for all four comparisons.

| Maximum error vs FP64 omission | State, single cut | State, two-page cuts | Pages, single cut | Pages, two-page cuts |
|---|---:|---:|---:|---:|
| Nonpositive features or queries, count | 0 | 0 | 0 | 0 |
| Query mass, relative | 1.51e−6 | 1.51e−6 | 1.51e−6 | 1.51e−6 |
| Mean probe, combined K/V gradient relative L2 | 2.84e−6 | 2.84e−6 | 4.65e−8 | 4.65e−8 |
| Mixed output, absolute | 5.03e−7 | 5.03e−7 | 5.03e−7 | 5.03e−7 |
| Individual state input gradient, random probe relative L2 | 5.11e−4 | 3.24e−4 | 4.88e−8 | 4.88e−8 |
| Absolute residual on omitted K/V or write gradients | 4.77e−7 | 4.63e−7 | 2.13e−13 | 2.13e−13 |

The first four rows are the registered checks. The other two are diagnostics. The maximum pre-subtraction to retained mass ratio reached 4.87 billion in one feature and 38.69 million in one query. For the gated adversarial example, the largest key-gradient relative error was 5.11e−4 with state widening alone. Widening the page contractions reduced the maximum across **all** key-gradient cases to 2.68e−8. In the mixed reader, the query gradient still had a 1.60e−4 relative error on the distant additive fixture with either method. Its maximum absolute error there was 7.08e−7. A small aggregate error cannot license a stronger per-input claim.

## Longer prefixes in scalar arithmetic

A separate [scalar example](scalar.py) holds the selected ages at one and two pages. It changes only the number of earlier weak writes. The 80-digit geometric reference and all comparisons use the same rounded page terms. This is a chronological scalar calculation, without the production reduction order. Relative errors below are maxima over seven lengths, ending at 32,768 pages of 16 tokens.

| Computation | Sensitive coordinate | Whole query |
|---|---:|---:|
| Original prefix-log ordering with FP64 arithmetic | 2.10e−4 | 1.67e−6 |
| Subtract log prefixes before adding log write | 1.32e−4 | 1.05e−6 |
| Direct short powers of the constant forget factor | 3.44e−7 | 2.65e−9 |
| Positive omission | 4.04e−16 | 5.94e−16 |

For the original log ordering, the largest errors occurred at 8,192, 16,384 and 32,768 pages. The query remained below 5e−6 and every mass was positive. Its most sensitive coordinate had roughly 126 times as much relative error. Direct powers depend on the constant factor in this example. No model processed a 524K document here.

## What did the precision changes cost?

Each entry is a median of 24 ratios, calculated within the same page count, cut, route and gate condition. We took eight cyclic timings per method in each of two fresh processes and compared median forward-plus-backward process times. Ratios below one favor the named method. The saved storage counts distinct allocations held by autograd at the end of forward, excluding inputs and outputs. Both processes recorded the same counts and numerical errors.

| Method | CPU time vs original A / B | CPU time vs positive tiles A / B | Faster than positive tiles A / B | Saved bytes vs original |
|---|---:|---:|---:|---:|
| Original subtraction | 1.00 / 1.00 | 0.480 / 0.484 | 24 / 24 | 1.00× |
| Positive tiles | 2.083 / 2.065 | 1.00 / 1.00 | 0 / 0 | 0.021× |
| Wide state | 1.640 / 1.633 | 0.728 / 0.738 | 20 / 20 | 1.39× |
| Wide state and pages | 1.859 / 1.815 | 0.815 / 0.812 | 19 / 18 | 1.99× |

The **pages** variant reduced median CPU time by about 19% versus positive tiles, at roughly 101 times their retained storage. All 24 conditions in both processes were slower than original subtraction. Neither wider option is an obvious replacement for the training path. The positive implementation saves little extra storage because it reconstructs its contractions in backward. These counts cannot estimate peak allocation, available GPU memory or end-to-end throughput. The CPU was shared, and the second sweep waited for host memory before starting. No failed measurement was dropped from a completed set.

The full timing cohort had matching exact lanes and no parity failure. The worst relative L2 discrepancy across all input gradients compared to positive tiles was below 6 × 10⁻⁷ on that cohort. It does not include the adversarial gradient fixture above. Any future device experiment should retain that separate stress case, test real K/V archive costs and report each input's derivative.

## Reproduction

Run from the repository root. Use fresh output paths. Both complete stress runs and both scalar runs must agree byte for byte within the recorded environment. Per-process timings will vary.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest --import-mode=importlib -q experiments/icml2027/wide_scan/tests
python -S -m wide_scan.review
for pass in a b; do
    python -S -m wide_scan.scalar > "$OUT/scalar-$pass.json" || exit 1
    python -m wide_scan.stress > "$OUT/stress-$pass.json" || exit 1
    python -m wide_scan.benchmark --out "$OUT/timing-$pass.json" || exit 1
done
cmp "$OUT/scalar-a.json" "$OUT/scalar-b.json"
cmp "$OUT/stress-a.json" "$OUT/stress-b.json"
```

[The verifier](review.py) checks the four evidence files, recomputes the scalar example, reproduces the stress-case maxima, checks all timing rotations and recomputes paired ratios. The original untimed eight-page smoke test expected saved bytes above zero for every method. The positive variant retained only views into existing inputs at that size. We corrected the fixture to require zero extra bytes there. The registered 64-page and 256-page conditions have complete 16-page chunks. Their measured storage is positive for all four methods.
