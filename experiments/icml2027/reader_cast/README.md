# F2 parameter casts during CPU decoding

This [registered diagnostic](DESIGN.md) asks whether converting weights
again on each ID contributes materially to [reader D](../reader_cost/README.md)
cost. It uses 11 independent requests for one generated sequence, including
two warmups. Only the four clean requests enter the paired comparison.
[Two trained F2 processes](TABLES.md) reproduced the uncached reference's full decision signature and posterior loss on all 64 forced predictions. Reusing BF16 linear weights for a single request reduced median process CPU time from 26.25 to 11.19 seconds in the primary run. Its paired ratio was **2.347×**. A fresh process gave 2.312×. The median first prediction including prefill changed by under 1% in each process.

The new cache held 381.40 MiB of BF16 weight copies during emission. Native autocast caching removed most of the repeated denoiser conversions but still converted the sliced vocabulary table 64 times. The request cache converted that table once. This is one generated input, batch size one, one CPU thread and a single trained checkpoint at step 8,954. The timing baseline here had autocast caching disabled. These observations cannot establish a speedup over native caching, production serving, GPU training, or across different sequences.

A [separate comparison](../cast_control/README.md) measures the same request against native autocast caching.

The following check recalculates every ratio, verifies all per-decision operation totals and checks the source, reference and evidence fingerprints.

```sh
python -BS -m reader_cast.analysis.verify | cmp - reader_cast/TABLES.md
```

## Reproduction

Run from the repository root. The tests construct tiny random CPU models
and check changed future IDs, exact emission bytes, copy terms, query counts,
block boundaries, cast reuse, model mutation and cleanup after exceptions.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/reader_cast/tests -v
```

For an authorized replay, set `ROUND` to the existing cycle-four run root.
Use the following entry point. It launches only the diagnostic in a clean
historical reader process. The child checks the design, old D timing archive
and fixture digests, the trained decoder proof, and the same F2 checkpoint
receipt and payload as the original decoder check. Each pass must reproduce
the old D decision signature and posterior loss. Only a complete passing run
writes JSON to standard output.

```sh
python -B -m reader_cast --root "$ROUND" > "$OUT"
```

## Reading the result

- `measured` stores CPU and wall nanoseconds for prefill, first ID and the
  next 63 IDs. `paired.cpu.total.U_over_R` compares whole requests in UR
  then RU order. Values above one favor R. Two pairs give a descriptive
  timing on this host with no population confidence interval.
- `phase` times the complete denoiser, both vocabulary linear operations
  together and the remaining work in each accepted step. Each column in
  `steps` has 64 entries in order. `totals` sums these. Timing the steps
  excludes prefill and release. The final step of each block commits it.
- `cast` covers emission only. Counts use observed ATen conversions from
  FP32 parameter storage to distinct BF16 storage, including parameter
  views. This build exposes `aten.to.dtype` in inference mode. The probe
  also accepts `aten._to_copy.default`. The `tied` counter isolates the
  sliced text table. `bytes` sums logical BF16 outputs. `R.retained`
  describes copies still held just before release. Native autocast caching
  (T) is enabled for its full request, so prefill can warm T before the
  first observed emission. Native behavior may vary across Torch versions.

The conversion probe times ATen calls under dispatch instrumentation. Its
CPU clocks cannot be subtracted from separate phase clocks. Logical bytes
omit activations, allocator overhead and backend packing. Measure on the
intended serving device before extrapolating any gains.

## Request lifetime

Use `with reader_cast.cache.request(net, "R") as adapter` around one
synchronous `dual_greedy.Session`, including its entire iterator. U preserves
the original uncached adapter. R keeps only eligible linear arguments keyed
by FP32 master storage, offset, shape and stride. The embedding lookup and
explicit FP32 paths retain their original precision. Parameter versions,
object identities and storage are checked at emission and exit. Copies
are released even on an exception. The caller must keep the model immutable
for the entire request. Concurrent updates, direct storage edits, training
and custom model extensions are outside this diagnostic's contract.
