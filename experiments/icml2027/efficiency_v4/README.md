# Round-four training efficiency

## Which hours count toward the training round?

The fields named `credited_hours` in this analysis and its original cross-checker count each retained optimizer step in the saved trajectory once. The scheduler ledger applies an additional condition for the 500-hour target. At [the recovery decision](../restart_audit/README.md) it credited 132.2453 H100-hours from completed allocations. The 230.8063 retained hours through step 9,728 include 98.5611 hours from interrupted allocations. The discarded 401-step suffix is excluded from both totals. The `observed_floor_met` field in the original sensitivity calculation compares the trajectory clock with 500. Only the verified scheduler ledger can establish completion of that requirement.

At the first common [round-four](../cycle_four/README.md) checkpoint, all four seed-42 readers had completed 120 updates and 62,914,560 positions each. Their synchronized updates totaled **1.62636 H100-hours**. The second read added 0.66% to flat update time and 0.79% to H/L update time. These are short training measurements. They establish neither serving cost nor a quality gain.

| Arm | 16K positions/s, all 8 cards | Update H100-h | Trainer H100-h | GPU samples × 8 | Mean busy | Mean used GiB per card | Sampled peak GiB per card |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | 350,180 | 0.40901 | 0.64614 | 73 | 99.37% | 72.45 | 72.93 |
| F2 | 347,427 | 0.41171 | 0.64673 | 75 | 98.73% | 71.54 | 71.70 |
| H1 | 357,435 | 0.40123 | 0.57031 | 72 | 99.04% | 71.64 | 71.64 |
| H2 | 354,335 | 0.40442 | 0.57910 | 73 | 98.86% | 71.26 | 71.42 |

Throughput divides positions by synchronized seconds over updates 21–120. Update hours count **all** credited updates once, including the 20 warmups. Trainer time at the checkpoint also includes validation, waits and restore work. Only the [scheduler ledger](../ops/controller.py) accounts for billed hours.

The independent GPU means use complete two-second eight-card samples. Match the first card's UTC timestamp to the interval ending at the update event and extending back by its measured duration. Omit updates with intervening development evaluation. Event logging can lag the kernel boundary. These samples approximate active time and memory, and cannot establish tensor-core utilization.

## Could the registered runs reach 500 credited hours?

At fixed 16K rates for the rest of this stage, the remaining 21,474,836,480 positions at **unmeasured** widths would need to average at most 124,565 positions/s per worker to reach the floor. That corresponds to 2.828 times as much time per position. This is a sensitivity threshold. Maintain the fastest safe execution and hold any method conclusion if the registered runs finish below the floor.

The table varies time per position for each unmeasured width relative to that arm's latest complete profile. The 16K tail uses the measured rate, including the shorter 15,936 × 16 adjustment. Projected phase costs are **remaining** scheduler hours under an illustrative billing assumption of 1.25 times update hours. The ideal wall-clock column sums the slowest arm at each stage with all four running concurrently, excluding queues and non-update work.

| Time factor | Full study update H100-h | Ideal remaining wall hours | Screen H100-h | Finalist H100-h | Reserve H100-h |
|---|---:|---:|---:|---:|---:|
| 1× | 252.35 | 7.94 | 211.81 | 67.73 | 33.86 |
| 2× | 387.80 | 12.24 | 279.54 | 135.46 | 67.73 |
| 3× | 523.26 | 16.53 | 347.27 | 203.19 | 101.59 |
| 4× | 658.72 | 20.82 | 414.99 | 270.91 | 135.46 |
| 8× | 1,200.55 | 37.99 | 685.91 | 541.83 | 270.91 |

At 8× the projected finalist charge alone exceeds the entire 500-hour finalist budget. The other rows still require reconciliation against actual remaining balances, the 7,500-hour ceiling and live reservations. Each of the four arms must also pass every stage gate and finish the curriculum. The tool has no admission or promotion function.

## Reproduce from private telemetry

Run from the repository root. Set `ROUND` to the private round-four directory containing `results` and `ledger`. Python 3.11+ needs no third-party packages.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -BS -m unittest discover -s experiments/icml2027/efficiency_v4/tests
python -BS -m efficiency_v4 "$ROUND" --through 120 --billed-ratio 1.25
```

On Python 3.12 the second command's stdout has SHA-256 `1d7bdc66e2cea97f155cea66b18ceabc9ff79a6350dfc70fae32607d5083f95e`. Later results can be checked at a common retained checkpoint after that width's 120-update profile. Only metadata, training counters, timing records, profiles and GPU logs are read. No weights, case records, prompts or scheduler calls are needed.

Optional `--available SCREEN FINALIST RESERVE` takes **net remaining** H100-hours at the same closed boundary, in that order, after all charges and reservations outside the projection. A negative projected margin indicates insufficient headroom under the stated scenario. Omission leaves margins unknown. The default billing multiplier of one is an optimistic lower bound. Refresh these assumptions at each length.

## Steady execution through update 7,424

The [matched late window](steady-7424.json) spans updates 7,297–7,424. Throughput includes all 128 optimizer intervals. For each arm, 127 were eligible for the independent board check. The development endpoint is excluded from sensor sampling because its timestamp can include evaluation. Each snapshot contains all eight boards. The data describe one allocation per architecture at seed 42.

| Reader | Positions/s on eight H100s | Seconds/update | Snapshots | Busy | Mean GiB per board | Used board capacity | Mean W per board |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | 349,925 | 1.4983 | 95 | 98.92% | 71.44 | 89.70% | 543 |
| F2 | 347,369 | 1.5093 | 96 | 99.00% | 71.15 | 89.34% | 553 |
| H1 | 355,934 | 1.4730 | 90 | 98.58% | 71.10 | 89.26% | 556 |
| H2 | 352,799 | 1.4861 | 95 | 98.81% | 70.92 | 89.05% | 561 |

All four arms passed 90% busy time. None exceeded 90% independently sampled board capacity in this window. The trainer's separate average fraction reached 90.23% on F1. The independent fraction uses the total and used columns from each board at the same instant. Neither utilization nor memory occupancy estimates the fraction of peak arithmetic throughput.

Within this interval F2 took 0.74% longer per update than F1. H2 took 0.89% longer than H1. Changes in clock rates and device placement can affect differences of this size. Across the four workers from launch through this point the optimizer clock credited 98.288 H100-hours, compared with 107.640 on the trainer clock. This is 19.66% of a 500-hour credited minimum. The end of 16K, the longer stages and other rounds require their own accounting.

```sh
python -BS -m efficiency_v4.steady "$ROUND_FOUR" --through 7424 > steady.json
cmp efficiency_v4/steady-7424.json steady.json
```

## Completed 16K stage

The [final 128 updates](steady-8834.json), steps 8,707–8,834, cover 66,839,552 positions per reader. The last update used 15,936 × 16 positions. Throughput includes all updates in this window. Board sampling excludes the two updates with development evaluation.

| Reader | Positions/s on eight H100s | Sampled busy | Mean used GiB per card | Sampled capacity used | Cumulative update H100-hours |
|---|---:|---:|---:|---:|---:|
| F1 | 344,360 | 99.60% | 71.44 | 89.70% | 29.378 |
| F2 | 341,888 | 98.96% | 71.15 | 89.34% | 29.635 |
| H1 | 350,056 | 98.44% | 71.10 | 89.26% | 28.869 |
| H2 | 347,067 | 98.84% | 70.92 | 89.05% | 29.106 |

[Through step 8,834](through-8834.json) the update clock totaled **116.989 H100-hours** and the trainer clock totaled 128.400. The corrected second read coincided with 0.88% more cumulative update time for F2 versus F1 and 0.82% for H2 versus H1. These are single-run comparisons. The sensitivity scenarios extrapolate from the first 16K profile and do not measure longer stages or billed time.

## First sustained window at 65,536

The 120-update [qualification](through-8954.json) brought the round to 132.245 credited hours. The [next matched checkpoint](through-9088.json) reached 4,897,629,184 positions per reader and 149.282 credited H100-hours (162.903 trainer hours). The [latest 128 updates](steady-9088.json) are entirely within sustained training. Busy time and used capacity come from independent board samples during eligible updates. See [the sampling audit](../activity_phase/README.md) for why update-end values can give substantially higher readings.

| Reader | Positions/s on eight H100s | Sampled busy | Mean GiB per card | Capacity used |
|---|---:|---:|---:|---:|
| F1 | 75,009 | 49.09% | 8.08 | 10.14% |
| F2 | 73,752 | 47.94% | 8.13 | 10.20% |
| H1 | 72,577 | 48.39% | 8.15 | 10.24% |
| H2 | 72,042 | 47.49% | 8.20 | 10.29% |

Memory headroom supports an experiment with more retained activations. [The streaming candidate](../stream_c4/README.md) has CPU checks only. Cross-check the timing and development aggregates using `python -BS window_gain/midcheck.py` from `experiments/icml2027`. Regenerate either timing report with the preceding commands and the corresponding `--through` value. The sensitivity scenarios retain an assumed remaining bill-to-update ratio of 1.25.
