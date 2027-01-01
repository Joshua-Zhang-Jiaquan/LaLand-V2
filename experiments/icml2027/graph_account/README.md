# Generated decoder replay costs

[Verified charges](TABLES.md) · [Arithmetic and timing](../graph_device/TABLES.md)

Both jobs completed. Together they consumed 5.2578 H100-hours. The 32-card QR7 reservation remains in transfer. The individual invoices belong to diagnosis only.

Replay the [component account](../unit_account/README.md) and add the
terminal bills for the [graph study](../graph_device/DESIGN.md). The
opening pins all four prior invoices and the public component result.
It requires a successful decoder comparison and the original charges
of 397, 541, 3,290 and 72 seconds on eight H100s each.

## Inputs

Use the [anonymous terminal format](../diagnostic_account/README.md#export)
with the same `stage_sha256` and one cumulative `entries` array. Supply
the raw file SHA-256 from an independent record.

| Study | Required order | Wall limit | Reservation |
|---|---|---:|---:|
| `numerical` | After the components closure | 30 minutes | 4 H100-hours |
| `throughput` | Optional, after exact numerical replay | 120 minutes | 16 H100-hours |

Each row has `study`, `status`, `created_ms`, `end_ms`, `billed_ms` and a
fresh `closed_sha256`. Use the authenticated terminal charge, including
setup, failures and overruns. A queued job has no terminal bill. A stopped
or aborted numerical attempt can be reported alone without a projection.
A stopped timing attempt still requires the earlier successful numerical
evidence.

For a pair, provide the separately pinned graph arithmetic projection
`{receipt, summary}` from the private numerical replay. The numerical
invoice must be successful and within limits. All five comparisons must
pass exactly. Public row digests and metrics must match the earlier
state_device candidate, including its restart. The ledger also accepts
a complete negative projection alongside a single numerical invoice.

The reviewer must check private receipt linkage, the allocation and
complete job roster before pinning. Before timing, verify the identical
release and every required state digest with [the private replay and
readiness checks](../graph_device/bundle.py). Public summaries omit these
fields. A malformed sequence requires separate reconciliation of all
charges. This account provides no dispatch or training authority.

## Reproduction

Run from `experiments/icml2027`. The first command accepts one numerical
bill. The second accepts one bill with its arithmetic result or both bills
together. Both print Markdown.

```sh
python -BS -m graph_account "$INVOICE" --sha256 "$INVOICE_PIN"
python -BS -m graph_account "$INVOICE" --sha256 "$INVOICE_PIN" \
  --arithmetic "$ARITHMETIC" --arithmetic-sha256 "$ARITHMETIC_PIN"
python -BS -m unittest discover -s graph_account/tests -v
```

`graph_account.account(path, sha256=pin, arithmetic=None, arithmetic_sha256=None)`
returns the checked report. Replace the single-row export with the complete
two-row export when timing closes. Each replay starts from the same
component balance. Never add their totals together.

`charge_ms` sums only the graph bills. Each reservation uses the tighter
remaining diagnosis or campaign budget and is replaced by the actual
charge at settlement. Negative room, out-of-window QR7 capacity and
overruns remain visible. The campaign includes diagnosis and keeps the
original QR7 transfer hold once. Costs use integer H100-milliseconds,
wall times use milliseconds and both studies earn zero training credit.
