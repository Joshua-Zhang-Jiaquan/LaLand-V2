# What rate can the next stages afford?

At the [13:14 UTC observation](../restart_audit/checked-10240.json), all four workers combined had 132.2453 eligible H100-hours from clean allocations plus 52.4883 optimizer hours saved in open continuations. Each reader had just one seed. This projection excludes 98.5611 optimizer hours saved in interrupted allocations and the discarded suffix. The scheduler still charges interrupted work. The latter two quantities cannot contribute to the 500-hour minimum.

If the four current allocations close successfully and maintain their own latest saved 128-step rates, the 65K end would bring eligible update time to **279.16 H100-hours**, leaving 220.84 until the floor. At unchanged rates across every later length the end would be 670.32. Later rates remain unmeasured. This supersedes the rate assumptions in the [admission projection](../restart_audit/README.md) only for this later snapshot.

## Two lengths share a budget

The four runs must each process 1,073,741,824 positions at each of 131K, 262K and 524K. The [starting ledger](../restart_audit/reservation.json) leaves 452.26 H100-hours in the finalist phase for **both 131K and 262K**. The 524K reserve has a separate 700-hour limit. A slower stage leaves fewer hours for the next stage in the same phase. These are planning estimates with the other charges held fixed. Every new request still needs live balance, reservation, closure, scientific and hardware checks.

For a phase, multiply its remaining positions across the four workers by eight GPUs, multiply by the assumed billed-to-optimizer ratio and divide by the available GPU-seconds. This gives the required harmonic mean positions per second per eight-card worker. The observed 65K reference rate was 73,200.

| Billed hours per optimizer hour | Minimum 131K and 262K rate | Fraction of 65K rate | Minimum 524K rate |
|---:|---:|---:|---:|
| 1.00 | 42,207 | 57.7% | 13,635 |
| 1.10 | 46,428 | 63.4% | 14,998 |
| 1.25 | 52,759 | 72.1% | 17,044 |
| 1.40 | 59,090 | 80.7% | 19,089 |

Values are rounded. At a ratio of 1.25, 58,560 positions/s at 131K leaves a requirement of 48,004 positions/s at 262K. A slower 131K result of 48,800 requires about 57,418 at 262K. Given the [extra checkpoint replay](../stream_outer/README.md), an increase in rate would need a measured explanation. Recompute this comparison after qualification and before reserving sustained training.

## Short qualifications have stricter time constraints

The registered 120-update profiles have 20 warmups and 100 measured steps. With zero overhead, they require at least 23,302, 27,962 and 32,897 positions/s at 131K, 262K and 524K respectively, using the full runtime limits. Actual requirements are higher because of initialization, safety margin, evaluation, I/O and replay. A phase can fit in aggregate while a qualification misses its deadline. Count profile tokens and costs once. A profile reservation must be reconciled to its actual charge before it is replaced.

## Reproduce

Run `python -BS -m phase_cost.curve | cmp - phase_cost/scenarios.json` and `python -BS -m unittest discover -s phase_cost/tests` from the experiment directory. The calculation reads pinned case-free aggregates. It cannot schedule training or transfer budgets.
