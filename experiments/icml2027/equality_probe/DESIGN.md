# Can a shared state transition compare two retrieved values?

A CPU mechanism check using generated IDs and the [four predictive students](../state_loop/README.md).
The question follows [failed distant arithmetic with successful page selection](../sums_262/README.md).
A label inferred by matching a supplied set of candidates is a different task.
Here the reader must produce one token from its entire active vocabulary.
Run no campaign, original development, confirmation or test input.

## Fixed before fitting

Use seed 42, PyTorch FP32 on one CPU thread, the tiny P1, P2, D1 and D2,
and the existing causal writer, lexical selector, corrected memory, state transition
and decoder. Disable the copy head for all passes. No teacher, answer prefix,
auxiliary loss, cross-example objective, or candidate set is available to the reader.
Fit each model independently for 192 AdamW updates from identical parameters, with
one fresh quartet per update. Use mean full-vocabulary cross entropy at one slot per row,
gradient norm clip 1, learning rate 0.003, betas (0.9, 0.95), epsilon 1e−8,
weight decay 0.01 on all participating parameters, and no learning rate schedule.
The final update is the sole comparison. Retain losses during fitting for diagnosis.
This is a deliberately different objective and geometry from staged language training.

Each family has four versions of the same random history. Two distinct 8-token
keys each occur at the start of a 16-token page, followed at offset 15 by a value,
80 or 81. Cross the two values to make all four versions. The final complete page
repeats both keys and nothing else. The next token is 91 for equality or 90 for
inequality. Neither answer ID is in the input. Values never appear outside
their slots. Shuffle the rows. Hold the initial DDIM noise fixed within a family,
vary it across families, and keep this schedule identical between arms.
Check both selected page addresses on every ordinary pass. Record any misses.
The word after the query and all later IDs are always dummy input.
Mutate that entire block in the causal check.

Fit with 640 prefix tokens. The two records occupy pages 0 and 18, in random
key order. For new families also measure the longer 1,280-token prefix.
Use identical prefixes through position 623 and the same final query.
Insert 640 new nuisance tokens between that common history and its query.
The two modified tokens have 287 intervening positions. The later one has
336 or 976 intervening positions before prediction. All gaps exceed the
255 preceding tokens visible directly to the local writer. These are miniature
lengths. Changing length also changes rotary phases, context and noise indices.

## Measurements

Evaluate 24 fresh generated families at both lengths, paired across arms.
Report mean vocabulary loss, greedy accuracy, families with all four greedy
answers correct, and families with the correct strict sign of the equality
versus inequality margin on all four rows. A tie fails the strict test.
Report the mean signed margin, the average of the two equal-cell margins
minus both unequal-cell margins divided by four. Row constants cancel.
If the equality log odds are additive in the two bits within a family,
the signed margin is exactly zero. Such a model cannot have all four signs
correct. Full success does not locate the interaction in a specific layer.

Compare P2 to P1, D2 to D1, and each two-step model with its own feedback
disabled. Feedback removal feeds the original state to the second call and
also resets the base of that transition. It does not retrain a one-step model.
For each intact reader remove linear memory and sparse evidence separately,
then both together. Under joint removal all four rows must have the same
logits up to 0.00002 absolute error. If the control fails, withhold the result.
Use pointwise paired family bootstrap intervals at seed 42 for 10,000 draws.
These describe cases conditional on one fitted seed. Report every registered
comparison regardless of direction. No model advances on this result.

Only the two remote binary values and the final equality rule are shared
across families. The task is easier than comparing arbitrary language facts.
It tests integration for one balanced function with two selected pages at
short lengths. It cannot establish desirable 524K behavior, a causal language
gain, teacher benefit, a lower hardware bill, or superiority to a reference model.
The 500-hour training minimum and held-out gates remain unchanged.
