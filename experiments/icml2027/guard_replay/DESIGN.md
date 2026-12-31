# How much can we cap losses from an irrelevant distant match?

Fixed on December 31 after inspecting the first [two-length report](../dual_history/README.md), [strict-extension comparison](../strict_compare/README.md) and [analytical bounds](../history_guard/README.md) at step 10,882. That panel motivated this diagnostic. The step 11,394 comparison remains unopened at registration. All previous policies and outcomes retain their own definitions.

## One prediction rule

For the same prediction history, define B as the buffered continuation posterior, F as the full posterior and S as the strict-extension posterior. The [strict-extension rule](../strict_compare/DESIGN.md) changes only the eligible candidate list. Within each child the neural prediction and its cache blend receive equal sequence prior. Set β = 2^(−1/4). Allocate β to B and split 1 − β evenly across F and S. Form a probability distribution before observing each token. Update the weights only after observing that token. Reset the priors once per recipient. No parameter is fitted and no budgets are compared to choose a winner.

The sequence probability is at least β times that of B at every prefix. Consequently **cumulative** excess loss over B is at most log(2)/4 nats per recipient at every prefix. This guarantee concerns one recipient at a time. A single token can lose more. Altering a prior can shrink the size of losses without reducing the number of recipients harmed.

## Inputs and checks

Use the identical frozen F2 checkpoints at 10,882 and 11,394. Keep all 36 original reciprocal pairs, three English and 33 mathematics. Score the last 256 targets per direction with the intact and exchanged prefixes. Only the sparse index sees the exchange. Use the identical neural scores from each full checkpoint at 65,536 and 131,072 positions. Use one ordered lookup per target per reader. Reconstruct all three children from the same postings. Check the lookup against the full and cropped scans and confirm the strict decisions. Require replay of the earlier authenticated reports, every next-token probability and the per-prefix regret bounds. For the first step separately check the [bounds implied by the published means](../history_guard/bounds.py).

## Decision and controls

Use the 65,536 neural output at step 11,394 as primary. A favorable joint result requires a strictly positive lower 95% limit for all three quantities below.

- Mean buffered loss minus the guarded loss.
- Guarded loss under exchanged history minus the intact guarded loss.
- Reduction in mean harm relative to the original equal-prior mixture of B and F. Harm is positive excess loss over B, clipped at zero after averaging within each recipient. Keep all 72 recipients in the denominator.

Report the loss difference against each prior equal mixture, (B + F)/2 and (B + S)/2. Separately compare against both controls at the same budget, β B + (1 − β) F and β B + (1 − β) S. Require positive lower limits against both matched-budget controls before attributing an advantage to the split. None of the tests establishes equivalence if a contrast spans zero. Report regression counts and maximum harm. Use identical paired draws within language across readers and steps, 10,000 draws with seed 42 and realized group weights. Report differences between steps and results at the other neural width as secondary. These are pointwise exploratory intervals on a reused, mathematics-heavy training panel. They have no role in model selection, hardware admission or confirmation. No sealed inputs are used.
