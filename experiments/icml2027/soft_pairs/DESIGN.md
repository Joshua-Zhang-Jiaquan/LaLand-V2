# Does coupling selected values help the next-token model?

## Motivation

A [frozen readout](../neural_pairs/TABLES.md) of the P2 writer recovered
177 of 192 answers by combining values at the same offset. It solved only
three complete layouts. A [raw pairing table](../pair_probability/TABLES.md)
lost its advantage when the two values moved to different offsets.
The [separate page means](../page_comparison/TABLES.md) did poorly even
at fixed offsets. Here the student itself must learn a usable comparison
from next-token cross entropy.

## Architecture

Keep the flat P1 and P2 students, one prefix retrieval, the same causal
decoder, two 16-token historical pages and their native validity checks.
One residual transition defines P1. Two shared transitions define P2.
Read no token from the current block. No direct pointer, editing offsets,
task-specific logit channel, answer vocabulary mask, teacher or role labels.
All six fits use the unchanged tiny student initialization at seed 42.

On the two historical pages project each value to 16 dimensions with
the same bias-free learned matrix. Use RMS normalization with epsilon
1e-6. Let X and Y be the results. Project the mean of the 32 prefix plan
slots to 16 dimensions and normalize it in the same way to obtain q.
For each block apply a joint softmax over 256 scores

    s[i,j] = (X[i]·Y[j] + q·X[i] + q·Y[j]) / 4.

Compare three students per transition count.

* Native has no extra branch.
* Joint retains the entire distribution A.
* Marginal replaces A by the outer product of its two marginals.
  It retains the exact row and column weights before rounding, while
  breaking conditional association.

Both new arms reduce the weighted sum of elementwise products of X and
Y to a single vector. Use a bias-free output matrix initialized to zero.
Broadcast its projection to all 32 slots as a residual on the final hidden
vector immediately before the existing tied vocabulary projection. The
added input maps use the fixed PyTorch linear initialization in the same
order for both arms. The branch runs once per block as a tensor operation.
Mask incomplete pairs out exactly. No candidate changes upstream memory,
lookup, prefix accounting, or parameters in the original checkpoints.
Count all new parameters. The branch adds fixed work per block and no new
prefix scan. No claim about served latency follows.

## Registered comparison

Use [the scattered-value generator](../scattered_values/README.md), pin
`0d2b4a1c02cb9b06c2c9483f1e585375c2e129ee30cfbc82e06707219f86579a`. Each quartet shares a prefix except for
the two binary assignments. The two value locations are drawn independently
per training quartet and shared across its four assignments. Keep the
[original training order and schedule](../equality_probe/run.py), 192
updates with four rows of length 640, full 96-token cross entropy, clipping
at one and AdamW with learning rate 0.003. One pass only. All six fits must
report. No validation selection. A training step has four predictions.
No real training tokens or H100 hours enter this study.

At 1,280 visible positions score fresh, common, split, unseen and distractor
views with identical layouts in every arm. Check every retrieved pair and
retain misses. Compute NLL over 96 IDs, greedy answers, strict wins over
the other frequent label, complete layouts and one- and two-name changes.
Compare matched layout losses. Resample whole layouts 10,000 times with
NumPy PCG64 seed 42. Report pointwise percentile intervals, paired signs,
and negative outcomes including all views. They do not cover training
variability or selection across development studies.

**Primary test** uses split offsets in P2 on 12 new layouts, 192 answers.
Require both native minus joint and marginal minus joint loss intervals
to lie above zero. Joint must also solve more complete layouts than each
control. Test P1 in the same way as a descriptive replication. Show P1
minus P2 loss by branch for every view. Joint-only success cannot establish
a loop advantage. A narrow success on familiar IDs cannot establish value
transfer. Separately diagnose whether P2 uses the full coupling and feedback
at fixed weights. No result here can qualify model scaling.

## Integrity

Compare each fresh branch with the exact native student before optimization.
Check complete branch removal, missing-page handling, page exchange and
independent within-page permutations at the branch input. Directly check
the score and marginal equations and first derivatives on small arrays.
The writer can encode local order, so invariance at the branch input need
not hold after moving ID tokens in the prefix.

For every fitted model compare intact versus all memory removed on the
full split panel. For augmented fits also suppress the branch alone, for
joint fits use the marginal reduction with joint weights, and in P2 suppress
the feedback path. Check future mutation and row permutation on the first
quartet of each view. Require the original 0.00002 numerical tolerance on
those logits and equality across all assignments with no memory. Save
per-example scores only under private storage. Report the fixed-weight
contrasts separately from matched fits.
