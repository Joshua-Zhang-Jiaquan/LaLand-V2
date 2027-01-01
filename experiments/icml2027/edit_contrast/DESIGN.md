# Does a weak interaction need a stronger learning signal?

The four [unmodified students](../equality_probe/TABLES.md) predicted half the answers correctly. We have also inspected the intact P2 Product result in the [page comparison](../page_comparison/DESIGN.md). It answered 96 of 192 correctly on the four-record task. We register the following training objective before fitting it. No change to the page comparison, campaign recipes, data or promotion rules.

## Hypothesis

A balanced quartet removes the predictive value of either bit alone. A reader can reduce vocabulary loss by learning the two frequent answer IDs while making almost the same prediction for all four versions. A small relative preference that tracks both edits can then be difficult to train. Test whether scaling the *training* contrast across histories improves an ordinary one-row prediction at inference.

In a generated training quartet let $d_i$ be the logit of the larger of the two observed target IDs minus that of the smaller one. Define $s_i$ as +1 for the larger ID and −1 for the smaller. Both signs occur twice. Set $u_i=d_i-\bar d$ and use

$$
L = L_{\rm vocab} + 0.1\,\frac14\sum_i \log(1+\exp(-s_i u_i / T)).
$$

$L_{\rm vocab}$ is the original mean over four full 96-ID cross entropies. Compare two new fits to each existing CE fit.

| Training loss | Temperature |
|---|---|
| Unit | $T=1$ |
| Scaled | $T=\max(10^{-3},\sqrt{\frac14\sum_i u_i^2})$ with detached temperature |

Both variants receive the same target IDs during optimization. Only the temperature changes. Keep the gradient through the centering term. Adding a different scalar to all logits in each row, changing the common binary logit bias, or exchanging the two answer names everywhere leaves the auxiliary objective unchanged. At identical predictions the auxiliary gradient is finite and changes sign with the desired answer. Because the scale is detached we are specifying an update rule. The derivative of the forward expression including a recalculated temperature would differ. Use the original global gradient clip.

## Controlled comparisons

Use both P1 and P2, each with the original fixed condition and with Product. Train the eight additional models from the common initialization for 192 updates on precisely the same 192 training quartets. Use the [original optimizer](../equality_probe/DESIGN.md) and [Product branch](../page_comparison/reader.py). No copy head, new inference parameter, extra lookup, evaluation-driven tuning, label-dependent inference, training across rows in the forward pass or post-hoc decision rule. The full-vocabulary greedy answer and loss remain primary inference outputs. Record training CE, contrast loss, temperature, clip counts and mean signed binary margin over contiguous blocks of 32 updates.

Evaluate the original 24 held-back generated backgrounds at both lengths and the 12 [competing-record layouts](../equality_probe/BINDING.md). Require the existing memory, causal and permutation checks to pass unchanged. Preserve all rows, including retrieval misses. At four records use joint memory removal and, on P2 only, feedback removal. For Product also remove only the added comparison at fixed weights. Match each outcome within layout. Do not feed other examples, competing answers or labels at prediction.

Primary question for P2 Product — does Scaled solve strictly more complete four-record layouts by full-vocabulary greedy choice than **both** Unit and CE? Show paired layout outcomes and all alternatives, even on a tie. Check the same criterion separately for P1 Product and both original readers to distinguish effects of the extra transition, comparison and supervision. Report successes with all 16 binary signs positive as secondary. Use simple paired counts on 12 reused layouts. No population confidence, model nomination or scaling claim follows. The two-record task can reward a counting shortcut. A gain there without four-record success is inconclusive.

These CPU-only artificial tasks have short inputs, two values and one fixed comparison rule. The contrast is a different training signal from [four-distinct-answer assignment](../paired_objective/README.md). Normal language modeling does not supply matched quartets automatically. The work cannot establish better text prediction, distant recall at 524K or a measured speedup.
