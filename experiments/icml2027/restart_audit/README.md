# Where the four 65K runs stopped

Every scheduler receipt for attempt 004 shows `job_stopped` at **09:28:21 UTC on 31 December 2026**. The last common saved step is **9,728**, corresponding to **5,568,717,824 training positions per reader**. The four job runtimes were 12,640–12,690 seconds, below the configured 43,440-second limit. The separate [job-level events](cause.json) identify **insufficient budget** for every reader. All four JobStopping events have the timestamp 09:28:15 UTC, six seconds before termination.

The member-level balance inspected after the stop was negative on the original project, despite a positive project-wide balance. Both balances on the alternate project were positive at the time of inspection. Balances are snapshots in platform units. They cannot establish the availability of hardware or authorize another allocation. Project identifiers and amounts are private.

[Decision and replay plan](DESIGN.md) · [Verified aggregate](stopped.json) · [Saved language results](../window_gain/evidence/ordinary-9728.json) · [Cumulative timing](../efficiency_v4/through-9728.json)

| Reader | Last log | Unsaved updates | Unsaved positions | Unsaved optimizer H100 hours | Attempt 004 runtime in H100 hours |
|---|---:|---:|---:|---:|---:|
| F1 | 9,854 | 126 | 132,120,576 | 3.919 | 28.200 |
| F2 | 9,833 | 105 | 110,100,480 | 3.330 | 28.104 |
| H1 | 9,818 | 90 | 94,371,840 | 2.899 | 28.111 |
| H2 | 9,808 | 80 | 83,886,080 | 2.613 | 28.089 |
| Total | | 401 | 420,478,976 | 12.762 | 112.504 |

The saved trajectories contain 230.806 optimizer H100 hours and 245.003 hours on the recorded trainer clock across all stages so far. The abandoned suffix adds no progress. It used 12.762 optimizer H100 hours, within the 12.775 H100 hours elapsed from the four checkpoint events to the last logged updates. Both overlap the total allocation runtime. **Never sum those clocks.** Worker timestamps extend beyond the scheduler's reported stop. The audit preserves each clock separately. Scheduler runtime times device count is a resource estimate. Billing belongs to the campaign ledger.

The receipt check verifies the training prefix, latest checkpoint sidecar, development digest, chronological suffix, local timing and scheduler timeline. It binds the original board telemetry and execution records. It reads no weights, optimizer tensors, case-level test data or credentials. Weight integrity and actual restart readiness need independent validation. The aggregate was reproduced twice.

## Reproduction

Use the immutable private capture made before any resume. The separate cause audit uses the job events filtered by the four scheduler receipt IDs and job object type. It checks a single stopping event per job plus the member and project fields from the GPU project listing. Supply the digest of the independently retained private projection. The aggregate exposes only timestamps, the cause, balance signs and a receipt commitment.

```sh
python -BS -m restart_audit.cause --private "$STOP_ARCHIVE" \
  --projection "$PRIVATE_PROJECTION" --pin "$PROJECTION_HASH" \
  | cmp - restart_audit/cause.json
```

Each original run directory contains the full `training.jsonl` and `cost.jsonl`, receipt projection `scheduler.json`, latest pointer, checkpoint metadata, ordinary development record, 65K execution and replay records and attempt 004 board trace. Use the same projections byte for byte. The caller keeps these private. The program works with the Python standard library.

```sh
python -BS -m restart_audit --private "$STOP_ARCHIVE" | cmp - restart_audit/stopped.json
python -BS -m unittest discover -s restart_audit/tests
```

## First repeat after a restart

If all four original readers reach 9,856 with their charge histories intact, compare them with the stopped records. The first two resumed updates must have all eight sampled rank checks per reader. Those same-attempt samples measure a different comparison from the abandoned versus retained scalar trajectories. Record every difference over the repeated updates. A deviation beyond the trainer's one-update scalar tolerance is descriptive at later steps. This test cannot replace complete optimizer checks.

```sh
python -BS -m restart_audit.repetition --private "$STOP_ARCHIVE" \
  --root "$ROUND_FOUR" --report "$NEXT_AGGREGATE" --pin "$NEXT_HASH"
```

## AI-Infra queue receipt, 31 December 2026

At 10:28:31 UTC the [verified allocation](reservation.json) showed four queued jobs and zero running workers. The four prior runs ended for insufficient funds. Each fifth attempt uses the original release, seed 42, its own authenticated step-9,728 parent, priority 4 and a single node with eight H100 SXM 80GB cards. The four requests commit all 32 campaign slots. The scheduling events for every request mentioned insufficient node CPU capacity. These records do not establish that training resumed or that the 65K gate passed.

The reviewed stop is 10,882. Each request has an eight-hour running limit. The maximum additional reservation is 256 H100-hours. This takes the screen allocation from 422.749 to 678.749 of 900 and the campaign from 520.949 to 776.949 of 7,500. These are charged and reserved hours. A reservation does not count toward the 500-hour minimum for successful optimizer updates.

The [offline check](admission.py) verifies the fixed proposal and dispatch records against the interrupted run, the four private request and receipt pairs and the point-in-time scheduler projection. The projection contains the two recorded command outputs, one filtered active inventory, four job resource descriptions, command digests and the related scheduling events. Its recorded digest prevents substituting a later scheduler state. The private inputs stay off GitHub.

```bash
python -BS -m restart_audit.admission --ledger "$PRIVATE_LEDGER_ROOT" \
    --projection "$QUEUE_CAPTURE" | cmp - restart_audit/reservation.json
```

## What remains after the restart

The [sensitivity analysis](projection.json) is fixed at admission to the 65K recovery. It starts at **132.2453 verified update hours**. It removes the 98.5611 interrupted optimizer hours from the projection and does not count the 401 unsaved updates as new positions. It assumes all four readers continue to pass their gates and finish their allocations. For each reader use the measured 65K qualification rate for the remaining positions. Multiply optimizer time by 1.25 to illustrate billable work.

| Stage | Remaining positions per reader | Projected optimizer H100-hours across four | Projected billable H100-hours |
|---|---:|---:|---:|
| 65,536 | 1,210,056,704 | 146.70 | 183.38 |
| 131,072 and 262,144 combined | 2,147,483,648 | 260.35 | 325.44 |
| 524,288 | 1,073,741,824 | 130.18 | 162.72 |

At these rates the round would have about **278.95 credited hours after 65K** and **669.48 after 10B positions per reader**. The forecast counts 17.10 hours of optimizer wall time from a simultaneous restart, before queue delays, validation, saving and subsequent allocations. The longer lengths have no matched price or throughput measurement yet. The arithmetic does not establish feasibility.

Holding everything else fixed, a uniform later-stage time factor below about 0.566 would finish the four runs below the 500-hour floor. A factor above 1.390 would exceed the remaining finalist allowance under the assumed billing ratio. Faster training would warrant a fresh review of additional matched method work. A slower run requires a budget review before the next allocation. Completion remains subject to actual verified update hours, safety and development gates. The 65K reservation is subtracted once when planning, with no second charge for the same work.

Reproduce with `python -BS -m restart_audit.projection | cmp - restart_audit/projection.json` from the experiment directory. This offline calculation cannot dispatch work.
