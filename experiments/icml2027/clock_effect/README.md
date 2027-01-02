# Verify row-local clock and seed reuse

[Design and stop rules](../clock_device/DESIGN.md) · [Numerical adapter](../clock_updates/README.md) · [Reference comparison](../combined_effect/README.md)

Both arms keep the captured frozen teacher, per-row BF16 decoder weight refresh,
one prefix read, two shared state transitions and one autoregressive decode
per block in each generated 131,072-position D2 sequence. The candidate
reuses two clock inputs and a Gaussian seed within each serial row.
Clock projections and random draws still run at every visit. The schedule
changes the number of targeted constructors from 384 to six per rank and
update. Timing is needed to establish the net effect, including Python guards.

## Required evidence

Before release, fill the [device prerequisites](../clock_device/README.md) and
the three public file SHA-256 values in `clock_effect.BASE`. The latter cover
`combined_device/arithmetic.json`, `timing.json` and `matches.json`, including
the trailing newline. They differ from the raw private report hashes in
`clock_device.entry`. The reader requires the complete previous pair even for
an arithmetic-only clock result. It checks the timing receipt, billed duration
bounds and exact graph comparison before returning the combined reference.
The host authenticates the release, full event chain, allocation and billing
receipts separately with [clock_device.bundle](../clock_device/bundle.py).
Keep all raw reports private.

## Project from authenticated worker reports

Pass canonical worker dictionaries and independently acquired raw file hashes.
For numerical results alone omit both timing arguments and both timing pins.

```python
from clock_effect.project import project
from stable_device.entry import canonical

proof = project(
    combined, clock, combined_timing=old_t, clock_timing=new_t,
    pins=dict(combined=old_a_pin, clock=new_a_pin,
              combined_timing=old_t_pin, clock_timing=new_t_pin),
)
public_bytes = canonical(proof) + b"\n"
```

The projector compares the frozen teacher fingerprint, per-rank input and
teacher-target commitments, complete gradient inventories, metrics, weights
and AdamW states at both updates and their restarts. The projection contains
agreement flags and report-level digests. Verification of the original
tensor comparisons still requires private replay. Retain failed comparisons.
Stop before timing on any inexact internal or historical record, or if the
release and its numerical closure have not been verified.

The second allocation measures 100 updates after 20 warmups. A rate change
requires matching setup, all 120 inputs and metrics, complete states at
updates 1, 2 and 120, and passing memory caps. Without that evidence the
report withholds the paired effects. Per-update H100-seconds multiply
the observed time difference by eight. Only scheduler receipts establish
charges. Warmup sections cover updates 9–16. Within-trial block intervals
omit between-allocation variability. No training credit, extrapolation to
another width, or quality conclusion follows.

## Verify and render

Use canonical public receipt envelopes returned by the reducer, with launcher
seconds included for timing. From `experiments/icml2027`, run

```sh
python -BS -m unittest discover -s clock_effect/tests -v
python -BS -m clock_effect --arithmetic clock_device/arithmetic.json --sha256 "$A_SHA" \
  --timing clock_device/timing.json --timing-sha256 "$T_SHA" \
  --matches clock_device/matches.json --matches-sha256 "$M_SHA"
```

Omit the timing flags for an arithmetic-only projection. Without a projection
the renderer provides descriptive measurements only. `clock_effect.reference(timed)`
returns prior envelopes. `clock_effect.project.verify(proof, combined, clock,
combined_timing=None, clock_timing=None)` accepts the corresponding summaries,
returns the verified differences for eligible measurements and returns
`None` for valid unmatched or arithmetic-only results. Missing evidence or
contradictory projections raise an error. Call `matched(proof, clock)` only
after verification to test numerical agreement. These offline checks cannot
authorize an allocation.
