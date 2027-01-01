# Combined QR7 and original reservations

[Public snapshot](TABLES.md) · [QR7 evidence](external.json) · [Base evidence](../stage_account/evidence.json)

The temporary QR7 allowance adds 32 cards for the stated 48 hours. It changes neither the original 32-card pool nor any spending limit. The eight-card profile finished before the four transfer holds. The original diagnosis account already includes its 85 billed seconds. No charge is inferred from an open job's elapsed reading. The extra reservation stays in transfer until a verified close replaces it with one actual bill.

Reproduce from `experiments/icml2027` using one CPU thread.

```sh
python -BS -m qr7_account | cmp - qr7_account/TABLES.md
python -BS -m unittest discover -s qr7_account/tests -v
```

The public QR7 anchor pins the [historical reader attempts](at_booking.json) at booking. The verifier calls `stage_account.calculate` and converts hours back to integer H100-milliseconds. The table uses hours, minutes and seconds. `current()` validates the latest reader cutoffs against every prior paid attempt and the four original booking identities before recomputing available hours. The initial `snapshot()` stays fixed. The private ledger reconstruction verifies current source receipts at each release. The original cutoffs and the later external status readings are different observations.

## Optional cumulative closure replay

Use `qr7_account.snapshot(terminal, pin=reviewed_digest)` for a new independently authenticated export. The digest uses `restart_audit.digest`. The export contains `anchor` equal to `qr7_account.ANCHOR`, `observed_utc` as a whole UTC second in the same format as the public evidence, and a `closed` list with exactly one entry per known terminal allocation. Each entry has the following fields.

| Field | Meaning |
|---|---|
| `slot` | One through four in creation order |
| `evidence` | Unique SHA-256 of the privately verified request, receipt and closure bundle |
| `status` | `job_succeeded`, `job_stopped`, `job_failed` or `job_abnormal` |
| `start_ms`, `finish_ms` | Actual UTC execution boundaries in Unix milliseconds |
| `billed_ms` | Actual running milliseconds matching the interval |

The external reviewer authenticates the unique slot mapping, project, phase, times and completeness before pinning. Use the full cumulative export at each cutoff. The function keeps no state. It cannot authenticate a scheduler or detect an omission from an earlier export. A finish past expiry still incurs its full bill and increments `late`. Missing closures retain their reservations and count toward `unresolved_at_expiry` when the cutoff reaches expiry. The original pool stays pinned to its historical cutoffs even in later replays. This package performs no live inventory, submission, release or training decision.
