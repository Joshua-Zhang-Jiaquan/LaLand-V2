# Native autocast versus request-local BF16 copies

[Registered comparison](DESIGN.md) · [Frozen CPU implementation](../reader_cast/README.md)

The earlier diagnostic measured repeated conversions and compared U with R.
This follow-up asks how much R helps when T, the built-in PyTorch cache,
is available. Each of six triplets measures all three policies on the same
generated D input. The primary ratio is whole-request process CPU time
under T divided by that under R. Values above one favor R.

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
