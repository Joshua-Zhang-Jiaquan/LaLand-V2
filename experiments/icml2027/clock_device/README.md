# Conditional generated D2 clock check

[Design and stop rules](DESIGN.md) · [CPU mirror](../clock_updates/README.md) · [Historical comparison](../combined_effect/README.md)

## Operating contract

The host authenticates the scheduler ledger, final closures, paid costs,
budget, time and capacity. This package can verify a proposed allocation
and replay private observations. It has no scheduler client. Missing release
constants block specification creation, admission and device execution.

Before building an immutable release, reconcile the combined arithmetic and
timing pair. In `entry.py`, set `COMBINED_MS` and `COMBINED_RATE_MS` to the two
billed durations in milliseconds per allocation. Set `PRIOR_TIMING` to the
SHA-256 of the canonical timing report including its final newline and set
`UNIT["receipt"]` and `UNIT["closure"]` to the verified timing receipt and
scheduler closure hashes. The prior timing ticket, release and arithmetic
report hash must agree with their existing pins. No environment override
is supported. The worker verifies the elapsed launcher windows against the
bills. The host remains responsible for authenticating those bills.

* `allocation.scope` accepts the combined arguments and two additional
  terminal scheduler identities, `combined` and `combined_rate`. Supply
  `numerical` and `numerical_ms` only after this new numerical attempt
  succeeds. `diagnostic` always refers to the current slot.
* `entry.spec(rate)` and `entry.check_review(review, rate)` use versions
  `clock-d2-v1` and `clock-rate-d2-v1`. The review binds the prior ticket,
  raw report, worker receipt and terminal closure. Verify the release,
  complete module inventory, spec and roster before admission.
* `bundle.basis(entry.prior_for(pilot, rate), review, manifest, rate=rate)`
  replays the entire prerequisite chain. Use this check before allocation.
  The isolated launcher repeats it before worker entry.
* `bundle.replay(folder, ticket, expected=None)` verifies the numerical
  worker. Preserve negative results. Require the later timing admission
  check before accepting a numerical pass. `bundle.replay_timing(folder,
  arithmetic, ticket, expected=None)` also checks all 120 observations
  against combined timing. Each returns a summary and receipt digest.

## Offline tests

From `experiments/icml2027`, run

```sh
python -BS -m unittest discover -s clock_device/tests -v
```

The tests supply generated stand-ins for unfilled pins, two release pairs,
a mock historical component decision and an invented billing ledger.
They exercise numerical and timing receipt hashing, restart comparisons,
elapsed-time bounds and altered inputs. They provide no hardware result.
