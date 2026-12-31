# Can previous copy errors calibrate a sparse read?

## Question

The [fixed equal-prior mixture](../block_trust/DESIGN.md) incurred a large first-token penalty at 2,048 updates. The trained copy head already predicts when to copy. This experiment estimates a residual to that prediction from the same reader's past mistakes. It does not condition on whether the **next** target is available. It does not change training, addressing, query count, decoder state or the original checkpoint.

This study was designed after seeing development results from earlier readouts. Train the few additional coefficients on the original training packets only. Split fitting and validation by packet. Keep all confirmation, benchmark and final test material sealed.

## Model and loss

Let V be the vocabulary distribution and P the normalized pointer distribution aggregated across the 32 selected historical positions that share an ID. The existing aligned head supplies g in (0,1), the probability of using the pointer, and A = (1−g)V + gP. The same committed prefix is used by all methods. For the observed token y define q = g P(y) / A(y). Compute q in log space, including all repeated IDs. At an ID absent from both pages, q = 0. Include every ordinary prediction. Do not select for support.

Use a single bounded state per independent decoder stream, initialized at zero at the start of every 32-token prediction block. At slot t first compute a shift d from past information. Replace logit(g) by logit(g) + d. Only **after** the observed or generated token has been scored update

    s_next = (7/8) s + (1/8) (q − g).

The quantity q−g is the derivative of log A(y) with respect to the trained copy logit. Use g and q from the original head at this prefix, even when a correction was applied. No label, value from another branch or future token may enter the state. It needs no new projection. The loop can reuse log probabilities for the observed ID and the base gate. This experiment studies prediction of reliability within a block. Neither its state nor the small fitting set establishes improved long-context representation.

For features x and coefficients w set d = x·w. Use a shared convex surrogate with w initially zero,

    mean[log(1−g + g exp(d)) − q d] + 0.0001 ||w||² / 2.

The true change in log loss per observation is log(1−g+g exp(d)) − log(1−q+q exp(d)). Jensen's inequality makes the first expression without the penalty an upper bound. At zero shift this bound is tight. Full-batch double-precision Newton steps with backtracking must drive the gradient infinity norm below 1e−8 within 60 iterations and verify the upper bound and finite scores. A successful fit cannot worsen aggregate training loss up to numerical tolerance. No guarantee extends to new observations.

## Locked comparisons

All features are computed in this order. A is the unchanged reader. B fits only an intercept. C fits an intercept, the pre-token gate feature 2g−1, and an indicator of the first slot. D adds s to C. Compare D against C first. Compare against A and B as secondary checks. A separately reported control sets only the state input to zero in D at evaluation. Each correction shifts only the prior logit. Never choose the state decay, ridge, prior, feature scale or packet through post hoc search.

Use the seed-42 F2 reader at cycle-four update 2,048 and the unchanged full 16K lexical selector. Fit on 256 plain screen rows, evaluate on 128 plain rows from the early training packet starting at step 129. Use the signed releases from the [training replay](../bridge_probe/training.py). Order plain rows by the SHA-256 of the UTF-8 string `copy-state-42/{cohort}/{ordinal}` with zero-based source ordinal and cohort `screen` or `early`. Select the first required count within the corresponding packet. Verify file content hashes and reject duplicate training inputs or target suffixes across the two selected groups. The model has seen both sets during training. The early packet is only a transfer check for calibration, with no claim of independent language task performance.

Score the last 256 consecutive positions of each document in eight full 32-token blocks. At 16K process the entire document. For a 4K control score the same suffix after cropping the prefix using the original selector. Apply the frozen 16K fit unchanged. The primary contrast is C minus D mean per-token natural log loss on the early packet at 16K. For all methods report all, first and later tokens. Compute how much the gain changes between 4K and 16K. Use 10,000 paired whole-document bootstrap samples with replacement at seed 42. Preserve zero differences. For each model verify the closed form against explicit full-vocabulary arithmetic on a representative sample before interpreting small gains.

Only consider an existing development panel if the primary lower 95% bound is positive and D also beats A at 16K. Any transfer to another checkpoint requires a new training-only fit and disclosure. Do not launch a training job, change the active run, use any sealed task, or promote the technique from the training-packet check. Actual inference timing and longer-window checks remain separate requirements.
