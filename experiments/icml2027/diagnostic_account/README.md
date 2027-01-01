# Generated D2 diagnostic accounting

**January 1.** The [numerical job](TABLES.md) completed all six updates and was billed for 397 seconds on each of eight H100s. The [scientific gate](../diagnostic_summary/TABLES.md) failed. No sustained run followed. The [export](arithmetic.json) preserves the bill even though the study earned no training credit.

This offline report adds terminal charges to [the reader and QR7 account](../qr7_account/README.md).
All four reader cutoffs must be `11` with no reader holds. The 32 QR7 cards retain their
full transfer reservations. Previous paid time already includes the QR7 profile.

Run from `experiments/icml2027` with a separately reviewed export and its raw file SHA-256.

```sh
python -BS -m diagnostic_account "$EXPORT" --sha256 "$PIN"
python -BS -m unittest discover -s diagnostic_account/tests -v
```

The callable is `diagnostic_account.account(path, sha256=pin)`. Its time fields use
integer milliseconds. `charge_ms` and budget amounts include all cards. The exported
`billed_ms` and the reported wall limit and overrun describe a single allocation.

## Export

Supply exactly two JSON keys, `stage_sha256` and `entries`. The former pins the raw bytes
of `stage_account/evidence.json`. The latter lists the numerical closure and optionally
the subsequent throughput closure, in order. Every entry has exactly these six keys.

| Key | Value |
|---|---|
| `study` | `numerical` for 30 minutes, then optionally `throughput` for 120 minutes |
| `status` | `job_succeeded`, `job_failed`, `job_stopped` or `job_abnormal` |
| `created_ms` | UTC Unix milliseconds at request creation |
| `end_ms` | UTC Unix milliseconds at closure |
| `billed_ms` | Exact billed runtime, excluding queue time. A zero bill requires an unsuccessful closure. |
| `closed_sha256` | Unique SHA-256 of the private `closed.json` bytes |

Use lowercase hex. Keep the private closure, scheduler and project IDs outside this
export. Before pinning, independently check each job identity, final status, request,
hardware, clocks, numerical prerequisite and absence of overlap or prior charges.
The reader export has no per-job closing timestamps. Its digest cannot prove that
all four readers closed before the first request. The report cannot authenticate
a receipt, detect omitted jobs, or confirm live service capacity.

## Interpretation

Every replay starts from `qr7_account.current()`. Supply the entire cumulative export
once. Never add one report to another. A diagnostic charges eight times its billed
runtime to `diagnose` with zero optimizer credit. The campaign includes that charge.
Failed and overlong jobs retain their full bills. The report shows any negative room.
Budget checks cover the full booking at creation and the actual final bill. Capacity
assumes the unresolved QR7 holds throughout each interval. A closure past the temporary
allowance flags a capacity issue under that assumption.

A second record requires a successful numerical closure within all limits and no
time overlap. If the sequence is invalid, preserve the first report and reconcile
any additional bills separately. This command cannot approve or run an experiment.
