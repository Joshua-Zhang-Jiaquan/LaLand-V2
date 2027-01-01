# Limit excess loss from distant copying over every contiguous span

## Motivation and scope

The [earlier mixture](../guard_replay/README.md) limits excess loss over the buffered predictor at every prefix. It can spend gains made earlier on a later unrelated passage. This experiment asks whether a cap on posterior odds can protect every contiguous interval while retaining useful distant copies. The earlier quarter-bit results, [concentration audit](../guard_risk/README.md) and [eight-token repeat analysis](../suffix_repeats/README.md) are known. This follow-up is exploratory. It has no role in model selection.

Use the two original F2 snapshots, seed 42, and the identical 36 reciprocal pairs of continuous training text before exposure. Step 11,394 with the 65,536-position neural input is primary. Keep step 10,882, the 131,072-position neural input, and paired change. Each of the 72 histories ends with 256 scored targets. Freeze the neural predictions and swap just the first 65,280 positions of the sparse index with the partner. Every successor in this section precedes the targets by at least 65,537 positions. No new weights, teacher, held-out inputs, standalone long test or device allocation enter the comparison.

## Prediction before observing a target

At each prediction look up the four newest successors of the current four-token key once. Allow leftward extension through at most 16 positions. Use the existing [cropping rule](../dual_history/__init__.py) on those postings to produce the buffered posterior B, whose continuation index begins at position 65,280. Retain the exact neural and buffered updates, even when predicting with remote evidence.

Allow a remote vote D only if all longest full matches have successors strictly before the crop, the match has length at least eight and it strictly exceeds the longest buffered match. Give each tied winning posting an equal vote and add the votes for repeated IDs. Otherwise abstain. Only previously observed IDs participate.

Set A(z) = log(1 + exp(z)), C = log(2)/4 and u = log(exp(C) − 1). Initialize z = u at the start of each recipient. Define the alternative Q = (B + D)/2 when active and Q = B otherwise. Predict M = (B + exp(z) Q)/(1 + exp(z)). After observing token y update z to the smaller of u and z + log(Q(y)/B(y)). Never reset at a block boundary. Only one scalar of additional state is needed beyond the buffered posterior. There is no second network pass, vocabulary projection or index. On an abstention the new distribution equals B and z stays unchanged.

For any outcome with positive B, write v = z + log(Q(y)/B(y)). The excess loss is log(B(y)/M(y)) = A(z) − A(v). Since the next z is at most v, each excess is at most A(z) minus the next potential. Over **any contiguous interval** the sum telescopes to at most C in exact arithmetic. This holds within a single continuing stream. Crossing two independent resets can consume two budgets. The guarantee bounds losses relative to B and says nothing about absolute language quality.

## Controls and decision

Use the same D and Q in two controls, one with no cap after initialization, the other holding z fixed at u. Retain the earlier quarter-bit split and its matched-budget full-only and strict-only alternatives. Reproduce the previous [trained aggregate](../guard_replay/evidence/step-11394.json) exactly and replay the implied buffered scores from the original postings. Verify token probabilities and prior updates by a second implementation. For every recipient and exchanged history check the greatest cumulative excess over B among all contiguous intervals, including the empty interval. Use prefix sums and a running minimum. Check the bound to 10⁻⁹ nats. Show that the two matched controls need not satisfy this bound with generated sequences.

Use nats per target for mean likelihood differences. Use cumulative nats per recipient for the worst interval. Compute mean positive harm by clipping each recipient's mean excess over B at zero before averaging all recipients. Report activations, correct votes, pair signs, domain means, losses and whole-recipient harms. Compare at each width and step and show changes. Use 10,000 shared percentile draws of 36 whole reciprocal pairs, three English and 33 math, resampled within domain at seed 42. Include ties with tolerance 10⁻¹². No multiplicity correction. Drop no cases. No threshold search.

The joint diagnostic requires strictly positive lower 95% limits for all three primary quantities.

1. Buffered loss minus the proposed loss.
2. Exchanged minus intact proposed loss.
3. Mean reduction in worst interval excess versus the earlier matched-budget full-only alternative.

A claim of higher mean likelihood **from clipping** additionally requires positive lower limits over both controls with identical proposals. Also report worst interval differences from both controls and the earlier split, and all mean differences from earlier policies. The theoretical bound, acceptance test and ordinary loss decision are separate. Repeated examination of these training histories, one training seed, a small English stratum and substitution of exact continuations all limit interpretation. These comparisons cannot establish semantic reasoning or transfer to another corpus.
