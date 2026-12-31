# Native autocast versus request-local BF16 copies

[Registered comparison](DESIGN.md) · [Frozen CPU implementation](../reader_cast/README.md)

The earlier diagnostic measured repeated conversions and compared U with R.
This follow-up asks how much R helps when T, the built-in PyTorch cache,
is available. Each of six triplets measures all three policies on the same
generated D input. The primary ratio is whole-request process CPU time
under T divided by that under R. Values above one favor R.

## Results

[Six paired comparisons](TABLES.md) · [Timing archive](measurements.json)

The request-local cache used **23.8% less process CPU time** than native autocast caching at the median of the six paired reductions. The median request took 14.651 seconds under native caching versus 11.149 seconds with request-local copies. The paired ratio was 1.312, ranging from 1.302 to 1.324 across the six triplets. The first prediction including prefill had a median ratio of 0.995. The following 63 decisions gave a median of 1.440. The optimization benefits repeated generation on this input. It offers little reason to prefer it for a single prediction.

All 21 requests, including warmups, agreed with the reference signature and mean posterior loss. These are repeat ranges on one generated input and a trained model using one CPU thread. The earlier [conversion measurements](../reader_cast/TABLES.md) found 381.40 MiB of retained BF16 weights for R. This study does not measure peak memory or H100 performance.

From the experiment directory, verify the released record with

```sh
python -BS -m cast_control.verify cast_control/measurements.json --sha256 5a2192876af85474d192490ce6c4b90fbf6c9e57ff0db9594804215b23e7c134 | cmp - cast_control/TABLES.md
```

## Commands

From the repository root, run the generated timing tests with no model
or third-party packages. They check the schedule, paired arithmetic,
integrity failures, stale summaries and changed decisions.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -BS -m unittest discover -s experiments/icml2027/cast_control/tests -v
```

For a new authorized timing run, point `ROUND` at cycle four and `OUT` at
a fresh JSON destination. The historical reader child uses one CPU thread.
Keep the SHA-256 digest in the run record for subsequent verification.

```sh
python -B -m cast_control --root "$ROUND" > "$OUT" && sha256sum "$OUT"
```

Use the recorded digest as `PIN` when rebuilding the Markdown tables.
This replay needs the checkout and aggregate archive only. It verifies
the external digest, embedded timing receipt, reference, source hashes,
trial order, signatures and every reported estimate. Hashes identify a
particular recording. Trust in its origin depends on the external record.

```sh
python -BS -m cast_control.verify "$OUT" --sha256 "$PIN"
```

## Interpretation

The archive preserves prefill, first step and remaining 63 steps separately
as integer nanoseconds. It pairs whole requests within triplets before
taking medians. It also retains all six ratios per comparison and stage.
A slow first step can offset a cheaper later decode on a short request.

Neither cache is free. T can hold copies made during prefill. R can retain
multiple BF16 views of tied weights through the two output blocks. Both
add to the FP32 model and any backend allocations. Timing includes cache
teardown, which need not return allocator pages to the OS. This experiment
does not measure peak memory or test concurrent serving.
