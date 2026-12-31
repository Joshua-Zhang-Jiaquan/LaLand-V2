# How fast would predictive-state students have to train?

The latest closed steps in the [account](../stage_account/TABLES.md) are F1 11,514, F2 11,514, H1 11,394, H2 11,394. The [outlook](../stage_outlook/TABLES.md) prices every remaining interval once. Any timeout makes the corresponding room estimate hypothetical. The budget calculation does not admit a job.

The mean column is a lower bound on position-weighted harmonic mean speed at 131K and 262K. The 131K column allows pauses but retains the 300-minute first 262K booking. The last column bounds the **fastest required reading** across those intervals and qualifications with one uninterrupted booking per interval, ideal staggering and zero overhead. Speeds are positions/s per eight-H100 worker, rounded up. For an integer ceiling R, the bound on a continuous reading is strictly above R − 1. Room is in H100-hours.

| Scenario | Modeled schedule | Finalist room | Students | Two-width mean at least | 131K mean at least | Fastest uninterrupted reading at least |
|---|---|---:|---:|---:|---:|---:|
| illustrative | complete | 91.919 | 4 | 207,670 | 184,188 | 248,941 |
| illustrative | complete | 91.919 | 2 | 103,835 | 92,094 | 113,679 |
| slower later | duration shortfall | 69.516 | 4 | 274,597 | 324,467 | 438,537 |
| slower later | duration shortfall | 69.516 | 2 | 137,299 | 162,234 | 200,257 |
| higher overhead | duration shortfall | 63.693 | 4 | 299,698 | 404,538 | 546,758 |
| higher overhead | duration shortfall | 63.693 | 2 | 149,849 | 202,269 | 249,676 |

Each student still requires 10B positions. To earn 500 aggregate optimizer H100-hours, the mean across **all five widths** can be at most 177,778 positions/s for four students or 88,889 for two, rounded to the nearest position/s. These are independent limits. Faster middle widths do not determine the overall mean.

The two-student calculation is a sensitivity check. The registered comparison has four students. See the [derivation and qualifications](README.md) and [numerical replay](frontier.json).
