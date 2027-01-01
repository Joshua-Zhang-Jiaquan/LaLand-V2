# Two ways to spend spare device memory

Run one preapproved **generated** component study only if the completed
[strict D2 measurement](../stable_device/README.md) passes numerical and
memory checks, yet the 95% upper endpoint of the synchronized rate at
131,072 tokens is below 131,558 positions/s. This is an optimistic
four-model budget screen. This rule permits diagnosing a shortfall.
It never approves a training round.

## Allocation

Require all four original readers closed and the three previous diagnostic
attempts settled, independent billing and phase checks, and a fresh one-use
admission. Count all submitted, queued, running and restarting jobs. QR7
has its own temporary allowance. No QR7 worker belongs to this comparison.
One node, eight full H100s, priority 4, 30 minutes at most, zero optimizer
credit. Reserve four H100-hours and account actual elapsed time, including
failures. One worker per GPU without restart. The 524K standalone hold
must be present. Do not load language, development or sealed examples.

## Measurements

* Even local ranks independently run the [decoder](../decoder_unit/DESIGN.md)
  study on four cards. Compare the eager causal decoder with separate
  captured forward and reverse passes.
* Odd local ranks independently run the [vocabulary](../vocab_unit/DESIGN.md)
  study on the other four. Compare the native head with reusable FP32
  workspace for the loss derivative.

Use fixed generated inputs and the device shapes and alternating orders
in the respective designs. Use the strict kernel settings of the measured
worker. Require distinct physical devices, the same software stack and
intact numerical, replay and memory controls. Each process runs only one
study. There is no gradient communication or exchange of timed records
during execution. The launcher verifies and seals the eight outputs after
all processes exit. A failed control invalidates the combined report.
Keep device identities and raw timing windows private.

Follow the [fixed decision rule](../unit_summary/README.md) independently
per branch. A candidate must be faster by total wall time on every one
of its four cards and in each order pooled across its cards. A positive
screen justifies an integration test at unchanged work. It cannot estimate
the full update rate. Negative results and memory costs remain reportable.
These are within-node repeats under common conditions, with one input seed.
