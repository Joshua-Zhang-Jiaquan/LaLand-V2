# How fast would predictive-state students have to train?

The latest closed steps in the [account](../stage_account/TABLES.md) are F1 11,394, F2 11,394, H1 11,394, H2 11,002. The [outlook](../stage_outlook/TABLES.md) prices every remaining interval once. Any timeout makes the corresponding room estimate hypothetical. The budget calculation does not admit a job.

The mean column is a lower bound on position-weighted harmonic mean speed at 131K and 262K. The 131K column allows pauses but retains the 300-minute first 262K booking. The last column bounds the **fastest required reading** across those intervals and qualifications with one uninterrupted booking per interval, ideal staggering and zero overhead. Speeds are positions/s per eight-H100 worker, rounded up. For an integer ceiling R, the bound on a continuous reading is strictly above R − 1. Room is in H100-hours.

| Scenario | Modeled schedule | Finalist room | Students | Two-width mean at least | 131K mean at least | Fastest uninterrupted reading at least |
|---|---|---:|---:|---:|---:|---:|
| illustrative | complete | 84.421 | 4 | 226,115 | 215,348 | 291,056 |
| illustrative | complete | 84.421 | 2 | 113,058 | 107,674 | 132,910 |
| slower later | duration shortfall | 40.461 | 4 | 471,777 | 26,407,979 | 35,692,034 |
| slower later | duration shortfall | 40.461 | 2 | 235,889 | 13,203,990 | 16,298,675 |
| higher overhead | duration shortfall | 43.864 | 4 | 435,176 | 2,535,387 | 3,426,734 |
| higher overhead | duration shortfall | 43.864 | 2 | 217,588 | 1,267,694 | 1,564,809 |

Each student still requires 10B positions. To earn 500 aggregate optimizer H100-hours, the mean across **all five widths** can be at most 177,778 positions/s for four students or 88,889 for two, rounded to the nearest position/s. These are independent limits. Faster middle widths do not determine the overall mean.

The two-student calculation is a sensitivity check. The registered comparison has four students. See the [derivation and qualifications](README.md) and [numerical replay](frontier.json).
