# Round-four training efficiency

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
