# Batched positive memory reads

[Design fixed before timing](DESIGN.md) · [Numerical evidence](evidence/numerical.json) · [CPU pass A](evidence/timing-a.json) · [CPU pass B](evidence/timing-b.json) · [Review](review.py)

**Batching saved 28–30% of CPU time relative to the previous positive reader.** Both variants were faster than that reader in each of 24 cases in both runs. The simpler batched variant still took about twice as long as the original surviving-subtraction method. Projecting last-chunk pages once brought no consistent additional speedup.

Keep the batched implementation as the faster positive CPU reference. Keep the [native implementation](../architecture/memory.py) and the [reported numerical failures](../../../results/icml2027/qualification/MEMORY.md) visible in all comparisons. No operator was promoted. GPU runtime, training throughput and long-range recovery remain unknown.

## What changed

A linear memory summary includes earlier writes that could also appear in the exact page read. The [original positive method](../positive_online/README.md) avoids subtracting nearly equal masses by excluding those writes during composition. It retains all forget factors, including those of excluded pages.

The [tiled version](reader.py) plans up to 32 queries from one immutable row at a time. A full summary is shared only when wholly visible and free of exact pages. A clipped or affected chunk supplies a local request. The planner shares identical requests and groups the others by visible and retained lengths. The [grouped implementation](transform.py) gathers the retained page IDs explicitly. Earlier queries use no later values. Gradients propagate through shared nodes and retained views. Only first derivatives are supported.

* **Batch** contracts the retained tokens in each group directly. It returned exactly the same state as the per-query positive reader on every timed case. The largest observed input gradient relative L2 difference was 2.01e−7 or less.
* **Factor** precomputes page matrices for the retained pages of the last visible chunk within a tile. The same page can serve several causal boundaries. The maximum state and gradient relative L2 differences from the positive reader on timed cases were below 1.44e−7 and 2.06e−7 respectively.

The [12 index schedules](arithmetic.json) explain why the second optimization depends on locality. With chunks of 16 pages and cuts of 64, the number of local terms fell by 14.2% for uniform addresses, 47.2% for the nearest addresses and 85.4% for repeated distant keys. Under uniform sampling, 28,847 of 30,528 older chunks counted separately within each tile had only one request. These calculations omit movement of the projected matrices, dispatch and the backward. They instantiate no model at 524K.

## Numerical evidence

The two independent stress runs reproduced identical files. Each run also required exact numerical agreement with the previously archived per-query aggregates. The [FP64 reference](tests/test_oracle.py) independently expands the contribution of every retained write with subsequent forget factors. Generated tests include zero gates, exact reads, padding, overlapping query histories, shared branches and unused pages.

| Worst value over the 47 stress cases | Batch | Factor |
|---|---:|---:|
| Nonpositive feature or query masses | 0 | 0 |
| Relative mass error | 1.65e−6 | 1.60e−6 |
| Relative state L2 error | 2.70e−6 | 2.10e−6 |
| Relative K/V gradient L2 error | 2.84e−6 | 2.84e−6 |
| Absolute mixed-read error | 5.03e−7 | 5.03e−7 |
| Relative mixed-read gradient L2 error | 4.12e−7 | 4.12e−7 |

These stress cases use single queries. They do not measure reuse. The broader tiled unit tests and timing cases check multiple queries per tile.

## Two timing runs

Each cell reports **pass A / pass B**. A ratio below one favors the numerator. First take the median total time for each treatment over eight rotations within each case. Then take the median of the paired ratios across cases. Four cases contribute to each row, covering two page counts and two gate settings. No additional selection or pooling across passes was applied.

| Pages per cut | Older pages | Batch / prior positive | Factor / prior positive | Factor / batch |
|---:|---|---:|---:|---:|
| 8 | Uniform | 0.847 / 0.832 | 0.842 / 0.815 | 0.989 / 0.980 |
| 8 | Nearest | 0.920 / 0.922 | 0.907 / 0.899 | 0.994 / 0.976 |
| 8 | Repeated | 0.719 / 0.717 | 0.719 / 0.698 | 0.994 / 0.988 |
| 64 | Uniform | 0.711 / 0.685 | 0.752 / 0.702 | 1.049 / 1.042 |
| 64 | Nearest | 0.660 / 0.619 | 0.693 / 0.628 | 1.053 / 1.023 |
| 64 | Repeated | 0.488 / 0.480 | 0.518 / 0.482 | 1.062 / 1.018 |
| **All 24 cases** | | **0.719 / 0.700** | **0.722 / 0.701** | **1.002 / 0.988** |

The second optimization beat batching in both runs on 11 of 24 cases. The corresponding overall ratios against **native subtraction** were 2.035 / 2.110 for batch and 2.084 / 2.120 for factor. The sum of retained storage bytes outside the inputs and outputs matched the original positive reader for every timed case. Temporary allocations during the tiled backward are outside that storage measurement.

These are single-thread process times on a shared CPU host. Both repetitions include append, address handling with preselected pages, bank and exact-lane outputs, a generated loss and the first backward. They exclude a learned router, the rest of the network and accelerator kernels. At most 256 pages, or 4,096 token positions, enter these timings. The two runs are descriptive repeat measurements. The number of timing samples is not an independent model or task sample count.

## Reproduce

Set `OUT` to a fresh absolute output directory. Generated tensor checks use the original research environment. The evidence verifier and index arithmetic can also run with only the Python standard library.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m positive_tile.accounting --check
python -m positive_tile.review
python -m pytest --import-mode=importlib -q experiments/icml2027/positive_tile/tests
for i in a b; do
    python -m positive_tile.stress >"$OUT/stress-$i.json" || exit 1
    python -m positive_tile.benchmark --out "$OUT/timing-$i.json" || exit 1
done
cmp "$OUT/stress-a.json" "$OUT/stress-b.json"
```

The measurements used the [fixed implementation](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/b76bdf7fb712e2156666847d345ff3436198650f728395a37793588e0a7dc75b). Timing samples will vary. The verifier checks both published sets, the common case identities and numerical thresholds.
