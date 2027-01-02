# Offline clock diagnostic charges

[Study design](../clock_device/DESIGN.md) · [Previous invoices](../combined_account/README.md) · [Clock agreement](../clock_effect/README.md) · [Historical fit](../state_history/README.md)

The account starts after nine closed diagnostics. The first seven cost
54,448,000 H100-milliseconds in total. The two combined bills must be independently
authenticated and both prerequisite comparisons must pass. Unfilled release
constants, missing public pins or unavailable verification code block the account.
No charges or measurements for the clock study are assumed.

## Inputs and reproduction

Run from `experiments/icml2027` with the reviewed clock release. Use the
[cumulative two-entry combined invoice](../diagnostic_account/README.md#export)
as `PRIOR`. Its SHA-256 must come from an independent review. The preceding
arithmetic, timing and agreement exports live in `combined_device/` with their
three pins in `clock_effect.BASE`. The account checks the original combined
commit and release, timing ticket, report, receipt, closure, both billed
durations, numerical report, design, CPU witness and prospective clock specs.
The clock agreement verifier replays the prior public comparison.

Use the same invoice format for `COST`. Keep one terminal `numerical` entry
or an ordered pair ending in `throughput`. The second export replaces the
first. Summing the two exports would double count the numerical closure.
For each result use canonical JSON ending in a newline and the SHA-256 of
the complete file. A and T are the numerical and timing receipt envelopes.
M is the matching `clock_effect` agreement projection for that evidence.

```sh
python -BS -m clock_account "$COST" --sha256 "$PIN" \
  --prior "$PRIOR" --prior-sha256 "$PRIOR_PIN"
python -BS -m clock_account "$COST" --sha256 "$PIN" \
  --prior "$PRIOR" --prior-sha256 "$PRIOR_PIN" \
  --arithmetic "$A" --arithmetic-sha256 "$AP" \
  --matches "$M" --matches-sha256 "$MP"
python -BS -m clock_account "$COST" --sha256 "$PIN" \
  --prior "$PRIOR" --prior-sha256 "$PRIOR_PIN" \
  --arithmetic "$A" --arithmetic-sha256 "$AP" \
  --matches "$M" --matches-sha256 "$MP" \
  --timing "$T" --timing-sha256 "$TP"
python -BS -m unittest discover -s clock_account/tests -v
```

* For a failed or truncated first attempt, retain its authenticated terminal
  bill even if no result exists. A numerical envelope alone can document
  failures. Missing agreement blocks timing.
* A second charge requires an in-limit first closure, five exact checks and
  a matched numerical history. If timing fails or is incomplete, use both
  bills with the arithmetic-only agreement and omit the timing arguments.
  No rate or downstream eligibility follows.
* Invalid files, contradictory trajectories, duplicate identities or a
  second attempt without the prerequisite stop verification. Reconcile all
  unresolved charges separately. Never take a missing bill as zero cost.

## What the balances mean

Each priority-4 attempt uses eight original cards. A 30-minute numerical
booking reserves four H100-hours. A 120-minute timer reserves sixteen. Full
billed time replaces each hold even on failure, stop or overrun. Diagnosis
and the enclosing campaign each record that charge exactly once. The four
QR7 bookings retain 5,510,400,000 H100-milliseconds in transfer within the
campaign. Capacity flags check the temporary QR7 time window. The original
32-card roster, pending work, scheduler identity and actual release equality
require separate host review. This account checks the prior release pins
and hashes the two expected specifications. Only the private manifests and
worker replay can establish the new common release.

`account(path, sha256=pin, prior=previous, prior_sha256=previous_pin, ...)`
returns the public snapshot. Use the CLI argument names with underscores for
optional keyword pairs. `opening(previous, sha256=previous_pin)` checks the
predecessor alone. `paid_base` takes the same inputs as `account` and carries
forward only a complete, successful, matched pair. Costs and holds in the API
use integer H100-milliseconds. Billed wall clocks use milliseconds per node.
No result authorizes scheduling, spending or training. Diagnostic credit is zero.

Only a successful matched timer adds conditional fits. They hold D2 at its
generated 131K rate while solving for the other five or seven student stages.
Historical and illustrative overhead remain hypotheses. No student quality,
262K speed, whole-round feasibility or roster change follows. Tests use
invented terminal bills, a duplicate public control for zero difference and a
stand-in for the independent clock trajectory verifier.
