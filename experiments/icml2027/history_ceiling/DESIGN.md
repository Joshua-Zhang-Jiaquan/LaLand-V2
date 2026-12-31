# How much ordinary loss could actually use a very long history?

Freeze this accounting rule before scanning lengths. A scheduled row at width
524,288 can contain several unrelated records. A target counts only when it
has at least D **contiguous prior positions from the same record in that row**.
Report D = 262,144, and D = 262,145 for the strict claim. The primary quantity
is the fraction of ordinary targets satisfying the strict condition. Also bound
disjoint 256-target blocks, every target satisfying that condition. Blocks
can have overlapping histories. They are not independent observations.

Only the 110 releases already inventoried for ordinary training and the 540
training groups that contributed them are in scope. Reuse the same builder,
index, length filters, record joins and domain slot totals. Read no token
payloads, model outputs, validation or test records. For the group ceiling,
project lengths only and apply the original inclusive 1,024–1,048,576 filter.
Export aggregate counts only. This exercise gives no clearance to train on
any additional record or to change the running experiment.

Compare the actual schedule with these **alternative**, optimistic bounds
on one reader's 1,536 ordinary slots at width 524,288.

1. Repack just the portions already assigned across the curriculum.
2. Repack whole records selected for ordinary training.
3. Repack only the suffixes discarded from those records.
4. Use all size-admitted lengths in the 540 groups, including the selected
   records. Also report the length-only complement by histogram subtraction.

All counterfactuals keep domain slot quotas, ignore the shorter widths'
demand, assume filler exists, and never reuse the same position. For each,
also calculate the tighter bound with at most one productive segment per
record. The controls keep corpus size and domain identity fixed for that
scenario. No estimate claims that a new schedule is feasible, clean,
semantically coherent or free of duplication. Count one record once in each
scenario regardless of how many chunks it contributes.

At D ≥ half the row width C, no row can contain two productive segments.
A segment earning b units of size u costs at least D + u b positions with
1 ≤ b ≤ B = floor((C − D) / u). Use u = 1 and u = 256 separately.
Any solution with k productive segments and s units from one record needs
kD + su positions and s ≤ kB. Fill segments up to B before opening another.
Exchanging units between two nonempty segments does not change their total
length, and emptying a segment saves D positions. Thus the marginal list
for length L is floor(L / (D + uB)) copies of B and one possible remainder
max(0, floor(((L mod (D + uB)) − D) / u)). Truncate to one marginal for the
one-segment rule. Pool marginals by domain and keep the largest up to its slot
quota. Prefix ties can always be broken in favor of earlier marginals.
Maxima for targets and blocks need not be achieved by the same allocation.

Report integer numerators and denominators. Compare the resulting bounds
with a purely illustrative 1%, 5% and 10% fraction of ordinary slots' targets.
Show lower bounds on how many additional full-width records would be
necessary at each fraction even with ideal placement. No threshold triggers
a decision or changes the registered evaluation.
