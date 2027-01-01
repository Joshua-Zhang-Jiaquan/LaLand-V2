# Reporting the fixed D2 hardware diagnostics

**Later evidence.** A [new strict worker](../stable_device/TABLES.md)
passed five comparisons and completed a separate speed test. The failure
below applies to the earlier release. Keep both outcomes in the record.

## January 1 decision

[Six updates](TABLES.md) · [Arithmetic](arithmetic.json) · [Snapshot comparison](identity.json) · [Charges](../diagnostic_account/TABLES.md)

**Hold the speed measurement.** Both implementations recovered within tolerance when restarting from their own first update. Neither repeated it byte for byte. Three cross-implementation checks failed. The first update had identical objective and gradient norm, yet its largest normalized tensor error was 1.50. At update two it reached 11.28, despite an objective difference of only 0.00000472. The largest allocation was 18.81 GiB on a candidate rank. Gradient snapshots increase these readings.

All eight first-row gradient fingerprints differed in every comparison, including the two passing restarts. This locates some variation before gradient synchronization. It does not locate the tolerance violation. The original [comparator](../generated_device/audit.py) combines errors across several tensors and the temporary reference files expire with the worker. The [identity projection](identity.py) checks the complete private report and releases only inventory equality. Measure the spread of repeated gradient calculations and keep separate per-tensor bounds on the next attempt. Preserve both implementations, all five checks and the tolerances.

The [release](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/df1341e0f6b30ebbd8de130a9ef6bc514716df10aeac73b8cfdd3027cb9f85ec) had 2,391 files. Its inventory digest was `18ff2c2a891922ab54b160aa575689578784c3f793d913fdb3e0db5149635ce9`. Two offline replay passes agreed on all observations and produced the same summary and receipt. The [scheduler bill](../diagnostic_account/arithmetic.json) was independently checked twice. Public reproduction verifies the published aggregates. Only the private report can establish the observed hash comparisons.

```sh
python -BS -m diagnostic_summary.table --arithmetic diagnostic_summary/arithmetic.json \
  --sha256 deee0bd20c7ba79d89645a6475643de1df8a2ab087aea899e4ea47f4f9f01047 \
  --identity diagnostic_summary/identity.json \
  --identity-sha256 904c4aaf9adce55d10331939c5182d8606cedc0ac78c3de2b72730d064d2f331 | cmp - diagnostic_summary/TABLES.md
python -BS -m diagnostic_account diagnostic_account/arithmetic.json \
  --sha256 2ebe2c793160a747d872962e424d7bbf8bb74dc95392e63575456076c31c72c4 | cmp - diagnostic_account/TABLES.md
```

The [summary reader](__init__.py) uses a complete case-free replay of the
[arithmetic diagnostic](../generated_device/NODE.md). A separate
[timing diagnostic](../sustained_protocol/README.md) requires a passing
arithmetic result on the same release. Use only a separately verified
scheduler closure and exact agreement between two validations of every
private input set. Never reconstruct missing results from the CPU fixtures.
The [schedule comparison](../state_admission/README.md) uses the frozen
January 1 budget scenario for four students. Recheck the actual phase
balances before making any training decision.

## Source of the observations

For each diagnostic, preserve the object with keys `summary` and `receipt`
returned by the corresponding bundle reader. A private replay must verify the
worker tree, complete event and state evidence, software release, device,
ticket and worker identity, plus the link to the arithmetic report.
Store only the case-free projection for this summary and record its SHA256
separately. No scheduler IDs, credentials or training records enter the table.
The arithmetic-only invocation supports completed numerical failures. An
interrupted worker has no complete summary. Its costs and errors still belong
in the research record.

From the experiments directory with the repository on the module path, run

```sh
python -BS -m unittest discover -s diagnostic_summary/tests
python -BS -m diagnostic_summary.table --arithmetic "$FIRST" --sha256 "$FIRST_SHA"
python -BS -m diagnostic_summary.table --arithmetic "$FIRST" --sha256 "$FIRST_SHA" \
  --timing "$SECOND" --timing-sha256 "$SECOND_SHA"
```

The table checks five numerical comparisons, six observation peaks,
all measured counts, the warmup sections and the duration and rate
algebra for both clocks. It reruns the same weighted interval routine on
the ten rounded block durations as a consistency check. Only the full
private replay can establish the correctness of the underlying readings.
The threshold reflects a 300-minute qualification at the following width
and the [staggered scheduling assumptions](../state_admission/TABLES.md).
The physical rates include positions without a language target.
No measurement here evaluates a trained reader or permits promotion.
