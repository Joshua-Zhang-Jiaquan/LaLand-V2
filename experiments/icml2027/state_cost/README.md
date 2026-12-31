# Can we afford the next comparison?

[Cycle-four forecast](../width_forecast/README.md) · [Fixed-condition experiment](../state_loop/README.md) · [Current phase ledger](../stage_account/TABLES.md)

The planning unit is **four students**, each training on 10 billion positions at seed 42. Each model uses eight H100s. Campaign room is split among phases. Unused confirmation, transfer and evaluation budgets cannot be counted here. This analysis applies the existing phase assignments and assumes no other work starts. It cannot reserve cards or authorize training.

## How to read the thresholds

Each model receives 6,778,774,528 positions at 16K and 65K combined, 2,147,483,648 at 131K and 262K combined and 1,073,741,824 at 524K. The short update at the end of the 16K stage counts only its actual positions. Suppose a phase has R aggregate H100-hours left and each student trains on N positions in that phase. Four eight-card runs have to achieve a position-weighted harmonic mean of at least 32 N / (3,600 R) positions/s per worker. This lower bound ignores setup, checkpointing, retries and evaluation. Paying 1.05 hours for each credited hour increases each minimum by 5%. Actual overhead and the teacher’s throughput must be measured.

There is a second condition because admission reserves a complete job. With the current durations, one 131K qualification holds 24 H100-hours and one 262K qualification holds 40. Four simultaneous 262K requests need 160 hours plus 0.1 hour of slack. Even with fully staggered requests, by the last admission every 131K stage must have completed. Its aggregate optimizer cost must fit into R minus 40.1 hours. The table does not subtract any of the earlier 262K profiles for this bound. If a column says “No room”, finishing that prerequisite is impossible for that scenario at any finite speed. Passing these inequalities is necessary and insufficient for admission.

The 500-hour optimizer floor is separate. At exactly 40B positions over four students it corresponds to a weighted harmonic mean of about 177,778 positions/s per eight-card worker. If the complete workload takes fewer than 500 credited hours, idle time and extra evaluations cannot close the gap. This threshold measures research exposure and does not justify slowing the code down.

## Verification

Only the two completed ledger entries through step 11,002 per reader enter this calculation. Each model's original training hours and excluded interruption are checked against the immutable evidence. Open requests after that boundary are represented by modeled future charges. Counting their reservations again would double-charge the projection. A new decision must use the current ledger including all reservations.

Run these checks in `experiments/icml2027` on the historical records. The [JSON report](estimate.json) includes the individual training rates, sensitivity to 5% overhead and reservations. The [tables](TABLES.md) use the lower bound of zero student overhead.

~~~sh
python -BS -m unittest discover -s state_cost/tests
python -BS -m state_cost | cmp - state_cost/estimate.json
python -BS -m state_cost --markdown | cmp - state_cost/TABLES.md
python -BS -m width_forecast --qualification-paid-hours 41.04
~~~

## What this means for the next experiment

The four completed 131K profiles cost 41.04 H100-hours together. Using those rates throughout the remaining curriculum gives **768.22** credited hours at the end of round four if the remaining updates all succeed. The [illustrative model](../width_forecast/README.md) leaves 76.50 hours for a future 131K and 262K phase. Its full four-student plan would need at least 249,538 positions/s per worker there. A staggered last admission would also need 262,234 positions/s through 131K. The current readers achieve [57,314 to 59,543](../width_activity/TABLES.md) positions/s at that width, before any new teacher overhead. The [CPU prototype](../state_speed/README.md) has no measured H100 rate. There is no evidence yet that the proposed four-student schedule fits.

Even the optimizer-only projection leaves 123.47 finalist hours. Four concurrent 262K qualifications would require 160.1. Staggering can help reservation pressure, but it cannot pay for the updates. Recompute from closed charges and profile the fixed-condition path before committing to a new comparison. This report leaves the students, phase budgets and admission rules unchanged.
