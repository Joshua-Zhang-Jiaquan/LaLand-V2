# Combined D2 diagnostic costs

[Both closed invoices](TABLES.md) · [Timing results](../combined_device/TABLES.md)

[Worker design](../combined_device/DESIGN.md) · [Prior charges](../reuse_account/TABLES.md)

This offline account starts after seven paid diagnostics, including the first
failed numerical comparison. It rechecks their 54,448,000 H100-milliseconds,
the choice of teacher capture and decoder refresh, and the separate transfer
reservation for 32 QR7 cards. Both new attempts use eight original H100s at
priority 4 with zero training or evaluation credit.

| Study | Wall limit | H100 reservation | Required public evidence |
|---|---:|---:|---|
| `numerical` | 30 min | 4 h | One closure after the component study |
| `throughput` | 120 min | 16 h | Second closure after successful arithmetic within limits, five exact comparisons and six matching public observations |

## Files

Use the [terminal format](../diagnostic_account/README.md#export) with the
same `stage_sha256` and an ordered `entries` array. Supply one numerical
entry or both entries together. Each has `study`, `status`, `created_ms`,
`end_ms`, `billed_ms` and the SHA-256 of its own private closure in
`closed_sha256`. Use authenticated terminal clocks in milliseconds. Each
bill replaces its reservation. Failures, stops and overruns retain their
actual costs.

Supply separate arithmetic and timing projections as canonical UTF-8
JSON with a trailing newline, each containing only `receipt` and
`summary`. Each receipt is the distinct SHA-256 from the corresponding
worker replay. The timing summary includes `launcher_seconds`.
Provide an independently recorded SHA-256 for every file, including the
invoice. Result clocks must fit the bill. Only billed milliseconds set
the charge.

## Reproduction

From `experiments/icml2027`, use the first command for a numerical closure
alone. Add the arithmetic arguments for a verified numerical comparison
or either outcome of the second attempt. Include timing when available.

```sh
python -BS -m combined_account "$INVOICE" --sha256 "$PIN"
python -BS -m combined_account "$INVOICE" --sha256 "$PIN" \
  --arithmetic "$A" --arithmetic-sha256 "$APIN"
python -BS -m combined_account "$INVOICE" --sha256 "$PIN" \
  --arithmetic "$A" --arithmetic-sha256 "$APIN" \
  --timing "$T" --timing-sha256 "$TPIN" > combined_account/TABLES.md
python -BS -m unittest discover -s combined_account/tests -v
```

Replace a first-only export with the cumulative pair. Adding these reports
would charge the first attempt twice. If an evidence file is inconsistent,
retain the cost record without that file. A second entry always requires
valid first evidence. Reconcile any out-of-order or unverified attempts
separately before proceeding.

## Interpretation

`combined_account.account(path, sha256=pin, arithmetic=a, arithmetic_sha256=ap,
timing=t, timing_sha256=tp)` returns the compact JSON-safe projection.
Omit both arguments for each absent result. `charge_ms` covers this series.
`diagnostic_chain_ms` includes the seven predecessors. Pool amounts use
integer H100-milliseconds. `opening()` returns the reconciled predecessor.
`paid_base()` accepts the same arguments with both results required and
returns exact balances only for a successful, in-limit pair with an intact
timing prefix and capacity checks.

`public_arithmetic_ok` checks the first closure, comparisons and the
available metrics and generated input digests against the prior graph
candidate. The timing flags cover the timing envelope alone. Separate
review must verify the private reports, every state and input comparison,
the immutable release, the invoice links, actual worker identities and
the live roster. This account grants no launch authority and establishes
no training rate.
