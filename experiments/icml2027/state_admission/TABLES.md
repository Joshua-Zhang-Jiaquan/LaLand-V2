# How fast would predictive-state students have to train?

The latest closed steps in the [account](../stage_account/TABLES.md) are F1 11,650, F2 11,650, H1 11,650, H2 11,650. The [outlook](../stage_outlook/TABLES.md) prices every remaining interval once. Any timeout makes the corresponding room estimate hypothetical. The budget calculation does not admit a job.

The mean column is a lower bound on position-weighted harmonic mean speed at 131K and 262K. The 131K column allows pauses but retains the 300-minute first 262K booking. The last column bounds the **fastest required reading** across those intervals and qualifications with one uninterrupted booking per interval, ideal staggering and zero overhead. Speeds are positions/s per eight-H100 worker, rounded up. For an integer ceiling R, the bound on a continuous reading is strictly above R − 1. Room is in H100-hours.

| Scenario | Modeled schedule | Finalist room | Students | Two-width mean at least | 131K mean at least | Fastest uninterrupted reading at least |
|---|---|---:|---:|---:|---:|---:|
| illustrative | complete | 112.649 | 4 | 169,454 | 131,558 | 177,809 |
| illustrative | complete | 112.649 | 2 | 84,727 | 65,779 | 87,540 |
| slower later | complete | 112.649 | 4 | 169,454 | 131,558 | 177,809 |
| slower later | complete | 112.649 | 2 | 84,727 | 65,779 | 87,540 |
| higher overhead | duration shortfall | 112.649 | 4 | 169,454 | 131,558 | 177,809 |
| higher overhead | duration shortfall | 112.649 | 2 | 84,727 | 65,779 | 87,540 |

Each student still requires 10B positions. To earn 500 aggregate optimizer H100-hours, the mean across **all five widths** can be at most 177,778 positions/s for four students or 88,889 for two, rounded to the nearest position/s. These are independent limits. Faster middle widths do not determine the overall mean.

The two-student calculation is a sensitivity check. The registered comparison has four students. See the [derivation and qualifications](README.md) and [numerical replay](frontier.json).
