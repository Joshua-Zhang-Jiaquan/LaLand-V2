# Can a two-step predictive state fit the phase budget?

[Fixed arithmetic comparison](../generated_device/README.md) · [Update loop](../sustained_step/RUNNER.md) · [Clock analysis](../sustained_rate/README.md) · [Phase calculations](../state_admission/README.md)

**On hold, January 1.** The [arithmetic result](../diagnostic_summary/TABLES.md) blocks this release. No 120-update rate is available.

## Decision before measurement

Use one fresh D2 student and a fresh frozen teacher. All data are generated. First finish the four readers and recover their signed-off development decisions and charges. Rebuild the source release, then replay the entire numerical comparison with its initial, update and restart witnesses. All five comparisons must pass. Retain the failure record if any check fails. A timing study requires its own proposal, approval digest, funding check, group inventory, receipt and closure. The numerical and timing records must refer to the same Git commit and release bytes. There is no automatic continuation.

This study asks whether the candidate can process the required volume of computation at one width. It cannot qualify a training run or measure language quality, the comparative benefit of a second transition, or speedup over the native implementation. It uses no training rows, development texts or independent evaluation examples. Do not change any current training worker or advance a training cursor.

At the current finalist balance a four-student round requires at least **131,558 positions/s** at 131K under the [staggered booking assumptions](../state_admission/TABLES.md). The combined lower bound across 131K and 262K is 169,454 positions/s per eight-card worker. These necessary conditions depend on the phase balance and the reservation for the first 262K measurement. Recalculate before any admission. No result at 131K can establish the rate at 262K. The full round also needs 500 credited optimizer H100-hours. Each independent student has a 10B position budget.

Compare the upper end of the synchronized interval with the 131K requirement. If it falls below that requirement, prioritize reducing per-update time before considering further schedules. If the interval covers the requirement, the comparison remains unresolved. A lower end above the requirement motivates checking the wall-clock rate and measuring the other widths separately. This is a planning heuristic conditional on an artificial workload. A result above any threshold supplies no dispatch authority. Keep the original budget, the four recipes and the single-seed constraint.

## Work and interpretation

One eight-H100 group runs the state_device candidate with the fixed 64 MiB DDP buckets. Use one node, two consecutive serial rows per rank and priority 4. A 120-minute limit reserves 16 diagnostic H100-hours. Charge actual elapsed allocation time on every exit. This is separate from the 30-minute numerical check. Both have **zero training credit**. The [inventory check](allocation.py) requires the closed successful numerical allocation. Keep the four separate QR7 identities, their temporary expiry, and all charges visible throughout.

The [step loop](../sustained_step/engine.py) makes 120 updates of 16 × 131,072 positions with the same synthetic input generator, objective, learning-rate horizon, fresh parameter initialization, frozen teacher and optimizer as the original D2 numerical check. The first 20 warm up the worker. The next 100 measure 209,715,200 positions. The full process handles 251,658,240 positions. Scheduled steps 10,883 through 11,002 locate the learning rates and inputs. AdamW starts at zero. An actual student at this point would instead carry trained weights, optimizer state, real multilingual inputs and a trained teacher.

Authenticate all 120 [input commitments](rows.json). Check every observed maximum against its eight rank times, the full clock on each rank, the memory bounds including warmup, and the complete event sequence. Enforce the 94.7% allocator limit and an estimated board peak strictly below 96.8%. Per-step end readings may miss external peaks. A utilization reading samples activity and does not measure arithmetic efficiency. Retain all observed failures. A partial run supplies no complete rate.

At counts one and two require exact equality with the original candidate's metrics and fingerprints of weights, buffers, clipped gradients, AdamW groups, counters and moments before using a rate. These comparisons do not check unobserved elementwise differences or subsequent updates against a native trajectory. Retain the corresponding terminal fingerprints at count 120. If a reported rate fails the early comparison or memory check, mark it unusable and preserve the observations.

The hardware worker checks the host memory allowance again and
[compares the first two updates](./__init__.py) before advancing. The
comparison covers the same recorded fields as the final check, including
the post-clip fingerprint, all metrics and the optimizer state. It excludes
the numerical run's separate pre-clip measurement. On a mismatch keep the
events already written and the failing rank and field names in the log.
An incomplete attempt supplies no rate. The offline validator also retains
a negative decision when reviewing a complete historical trace.

Record [coarse CUDA sections](../sustained_step/RUNNER.md#warmup-timing) for warmup counts 9–16. Compute the [phase breakdown](../sustained_rate/README.md#which-sections-account-for-the-time) separately. Keep counts 17 through 120 free of section timing.

Use the synchronized rate for the optimizer clock. Show wall-clock rate and chronological ten-update blocks alongside it. The wall estimate spans the completion marks of updates 20 and 120, including checks and event writes between them. It omits the last snapshot and teardown. The report also gives the longest worker duration and enclosing launcher time. The separate scheduler receipt determines cost.

The synthetic rows have uniform IDs and a controlled copied cue on linked rows. Four rows per update contain 64 tail labels each. Work rotates across ranks every eight steps. Energy use, device temperature, production input distribution, trained teacher behavior, longer widths and repeated allocations remain open. The ten-block intervals describe one profile. See the [estimator](../sustained_rate/README.md) for its exchangeability assumption.

## Independent replay

Run the first command with the training NumPy installation. The remaining commands use the standard library. Run in the experiment directory with that directory on the Python search path.

```sh
set -eo pipefail
python -B -m sustained_protocol.rebuild | cmp - sustained_protocol/rows.json
python -BS -m unittest discover -s sustained_protocol/tests -q
python -BS -m unittest discover -s sustained_rate/tests -q
python -BS -m sustained_protocol.bundle \
  --work "$TIMING" --arithmetic "$NUMERICAL" \
  --manifest "$MANIFEST" --receipt "$RECEIPT" > "$PRIVATE/checked.json"
```

The last command requires the private artifact directories and independently witnessed hashes. It never initiates a request. Keep raw worker, scheduler and scratch records in the private store. Publish only case-free summaries and reproducible checks.
