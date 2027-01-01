# Generated teacher and decoder costs

[Reconciled charges](TABLES.md) · [Bill](charges.json) · [Measurements](../reuse_summary/TABLES.md)

The [component study](../reuse_device/DESIGN.md) books eight original H100s for
20 minutes at priority 4. The reservation is exactly 8/3 H100-hours. Replace
it with the full terminal charge, including setup, failures and overruns.
Diagnosis is part of the campaign. The 32 QR7 cards remain reserved separately
in transfer. No training or evaluation credit accrues.

## Inputs and replay

Run from `experiments/icml2027`. Obtain the invoice and SHA-256 independently
of this calculation. Use the [terminal format](../diagnostic_account/README.md#export)
with the original `stage_sha256` and a single `entries` row. Set `study` to
`reuse`. Supply `status`, `created_ms`, `end_ms`, `billed_ms` and a fresh
`closed_sha256`. The bill must follow the integrated timing closure.
Queued work has no terminal bill.

```sh
python -BS -m reuse_account "$INVOICE" --sha256 "$INVOICE_PIN"
python -BS -m reuse_account "$INVOICE" --sha256 "$INVOICE_PIN" \
  --summary "$SUMMARY" --summary-sha256 "$SUMMARY_PIN" > reuse_account/TABLES.md
python -BS -m unittest discover -s reuse_account/tests -v
```

The first command reports costs alone. The second also replays the
[public component decision](../reuse_summary/README.md) from its canonical
aggregate with one final newline. Supply the SHA-256 of those exact bytes.
If a summary fails verification, reconcile the terminal charge separately
using the first command. A failed attempt, overrun, capacity exception or
budget breach keeps its charge and carries no decision.

## Importable results

- `reuse_account.opening()` replays the six pinned charges in four exports,
  [integrated arithmetic and timing](../graph_device/TABLES.md) and the
  historical match projection. Those bills used 53,328,000 H100-milliseconds
  including the first failed numerical comparison.
- `account(path, sha256=pin, summary=None, summary_sha256=None)` returns the
  checked ledger. `charge_ms` covers this attempt. `diagnostic_chain_ms`
  covers all seven attempts. `decision` remains null until a verified
  summary accompanies a successful in-limit bill.
- `paid_base(path, sha256=pin, summary=summary, summary_sha256=summary_pin)`
  requires that complete evidence. It returns exact paid balances for
  diagnosis and campaign, the latest cutoff, used commitments and the
  decision for a future offline reviewer. Continue from these balances only
  once. A negative result still counts as paid and has
  `decision["integration_candidate"] == False`.

Wall times are milliseconds. Pool balances and holds are integer
H100-milliseconds. Capacity checks use the historical QR7 window. The
reviewer must separately authenticate that invoice and summary describe
the same allocation, verify the worker receipts and check the live roster.
This account grants no permission to run work. A component choice requires a
fresh integrated numerical and timing comparison before claiming a new rate.
