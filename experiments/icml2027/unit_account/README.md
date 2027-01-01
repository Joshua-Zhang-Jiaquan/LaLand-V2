# One D2 component invoice

[Ledger](TABLES.md) · [Invoice](charges.json) · [Measurements](../unit_summary/TABLES.md)

The worker closed successfully after 72 billed seconds, or 0.1600
H100-hours. Both experiments shared this charge. Reproduce the table with

```sh
python -BS -m unit_account unit_account/charges.json --sha256 e19fb43f8c49b741d1502fe7fb25a85834ac9d729dc48b471fec2ab04622715d --predecessor stable_account/charges.json --predecessor-sha256 c1fa865281281b87c343fb2a0ff1690a5a615c58d1121065da7de76efdc296da --arithmetic stable_device/arithmetic.json --arithmetic-sha256 0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668 --timing stable_device/timing.json --timing-sha256 dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0 | cmp - unit_account/TABLES.md
```

The [component study](../unit_device/DESIGN.md) shares one 30-minute allocation
of eight H100s between decoder and vocabulary measurements. The booking needs
four H100-hours. The ledger charges eight times the terminal billed wall time
even for failed, stopped, abnormal or overlong attempts. It grants zero training
credit and no permission to run work.

## Reproduce

From `experiments/icml2027`, supply four independently pinned files.

```sh
python -BS -m unit_account "$COMPONENT" --sha256 "$COMPONENT_PIN" \
  --predecessor "$PAID" --predecessor-sha256 "$PAID_PIN" \
  --arithmetic "$NUM" --arithmetic-sha256 "$NUM_PIN" \
  --timing "$RATE" --timing-sha256 "$RATE_PIN"
python -BS -m unittest discover -s unit_account/tests -v
```

The CLI checks the inputs and prints Markdown. The equivalent Python call is
`unit_account.account(path, sha256=pin, predecessor=paid, predecessor_sha256=paid_pin,
arithmetic=num, arithmetic_sha256=num_pin, timing=rate, timing_sha256=rate_pin)`.

* `COMPONENT` follows the [terminal format](../diagnostic_account/README.md#export)
  with exactly one `entries` row whose `study` is `components`. Use the same
  `stage_sha256`, a fresh closure digest and a creation time at or after the
  throughput closure.
* `PAID` is the complete [strict invoice pair](../stable_account/README.md)
  in numerical then throughput order. Both must have succeeded within limits.
  The strict account already includes the earlier failed comparison.
* `NUM` and `RATE` are separate [public projections](../diagnostic_summary/README.md)
  with `summary` and `receipt`. All five numerical comparisons must pass. The
  ledger rechecks the timing clocks and intervals and applies the worker's
  shortfall rule. The usable synchronized 95% upper endpoint must fall below
  131,558 positions/s.

`charge_ms` includes only the new bill. `prior_charge_ms` covers the strict pair
and `failed_charge_ms` covers the initial comparison. Both earlier charges are
already in each scope's opening paid amount. The campaign includes diagnosis
and accounts for the existing QR7 transfer hold once. Wall times use integer
milliseconds and costs use integer H100-milliseconds. Both the reservation
and bill must fit. The ledger preserves overruns, negative room and QR7 window
violations.

A reviewer must independently authenticate the allocation, release, receipt
links, clocks, invoice completeness and live capacity before pinning the
exports. The public inputs cannot establish those facts or the outcome of the
component tests. Preserve and reconcile bills separately if a prerequisite
prevents replay. Keep raw receipts, job IDs and private records out of the table.
