# Comparing content from two already retrieved pages

This exploratory CPU experiment follows the [two-edit probe](../equality_probe/DESIGN.md).
We saw both deterministic controls stay at 48/96 ordinary answers
and 96/192 answers with four records despite selecting both pages every time.
This protocol fixes the next comparison before fitting the modified models.
It reuses development layouts. Keep the registered language runs unchanged.

## Mechanism

In the [predictive reader](../state_loop/model.py) the exact attention weights
pool the recent page and the two retrieved pages in one vector. A difference
between two independent values can be small in that average. Retain the whole
existing condition. Augment it with one additional term from the two selected
historical pages. For each output slot use the existing prefix-only pointer
bias before alignment and normalize separately over the 16 positions of each
page. This uses content and the existing gate, with no target, assignment or
preferred offset. No answer token is eligible for copying.

Write $a$ and $b$ for the RMS-normalized weighted sums of the two value
pages. Run three matched alternatives, each symmetric in page order.

| Name | Vector to project | Purpose |
|---|---|---|
| Sum | $(a+b)/2$ | Separate attention normalizers |
| Squares | $(a^2+b^2)/2$ | A quadratic function of each page on its own |
| Product | $a \odot b$ | A bilinear interaction between pages |

Apply the reader's existing exact projection, normalize the resulting vector
and add to the fixed condition once. Do this only if both pages are valid.
Use the same additional operations in the one- and two-step students.
The product introduces a direct comparison, but normalization, representations
of the values and decoding are nonlinear in every arm. The control conditions
can also combine both inputs. No new weights, postings, stored pages or
recurrent queries are allowed. The measured target is accuracy at matched
inputs and updates. An extra operation still costs time.

## Comparisons

Run all three choices in both P1 and P2 with [identical training, inputs,
noise, output projection and 192-step schedule](../equality_probe/DESIGN.md).
Each run begins from the same seed-42 parameters. Use the same no-copy
setting. Verify the untouched reader path, the two historical choices and
absence of a dependence on dummy future IDs. Check that the update vanishes
with either selected page missing. At the fitted checkpoint also set only
the added term to zero, preserving the original reader on the same weights.
Check the two-step model with feedback removed. Neither control changes training.

The primary descriptive question is whether P2 Product solves more of
the [twelve four-record layouts](../equality_probe/BINDING.md) perfectly
than **both** matched alternatives. Report every layout as the joint unit
for both strict signs and greedy answers, and every two-record quartet at
640 and 1,280. Compare P2 Product and P1 Product to assess a possible loop
advantage separately. Failure on all four-record variants leaves the mechanism
unresolved even if a two-record probe improves. Also report the original
unaltered students and the effect of removing the added term on each fit.
Do not choose a checkpoint or alter the decision based on intermediate results.

The 58,851-parameter test uses synthetic binary equality with known keys and
perfectly matched offsets. It cannot establish broad reasoning, language
quality, a benefit at 524K or a speed advantage. Every job here runs locally
on one CPU thread. No production training, additional GPU dispatch or sealed
panel is part of this experiment.
