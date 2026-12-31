# A causal one-scalar state for the trained copy head

## Motivation and scope

At step 2,048 the first-token result on [paired ordinary text](../target_support/DESIGN.md) indicates both benefits and large errors when a visible cue leads to misplaced trust. Whether the correct token appears on a historical page is unknown at query time. A readout can, however, learn from its own prefix within a block. This is a development intervention after inspecting the earlier scores. Freeze the design before computing mixture losses. The choice of gate is independent of the new state.

## One update per observed token

Fix the writer, historical pair, masked state and autoregressive decoder. Let A be the existing trained distribution **including** the copy pointer. Let B be that same hidden state's vocabulary-only distribution. These are already computed together by the paired scorer. The decoder sees the same committed token prefix in both channels. No branch chooses its own continuation. At the start of each 32-token block set the log odds of A versus B to zero.

1. Predict with `sigmoid(s) A + sigmoid(-s) B`. Do this before seeing the target.
2. After observing token y, update the single FP32 state `s += log A(y) - log B(y)`.
3. Reset at the next 32-token boundary. Do not use truth at unobserved positions, previous documents, the future score, link labels, answer lengths or retrieved target membership.

This is a two-expert Bayesian mixture using predictive evidence. It limits how much probability can be taken away from the vocabulary when the trained mixture is overconfident. It can also weaken correct copying. The inference path needs one ordered reduction over already emitted token scores and works with a teacher-forced exclusive prefix sum. Hidden states and the head producing A and B are shared. No language-model forward pass, second bank, extra historical page, hypothesis-specific trajectory or extra learned parameter is required by the rule. This is an operation count. Realized wall time remains to be measured.

## Predeclared outcomes

Use the 236 registered development documents, eight blocks each, 60,416 targets. Compare F2 at step 8,834 with the same full 16K native addresses both ways. The primary effect is baseline A nats per token minus mixture nats per token. Positive favors the mixture. Report F1, the equivalent change at 4K, the difference in context benefit (16K improvement minus 4K improvement), and the combined result on the previously registered [second gate](../cued_gate/DESIGN.md). Report the vocabulary-only control and the shorter control. Report first tokens and later 31 separately. Analyze 2,048 and 6,144 as exploratory checkpoints. Use the same rule in all domains and both architectures. Do not tune the prior after grading.

At block level the new negative log probability equals
`log(2) - logaddexp(-NLL_A, -NLL_B)`, where both NLLs are **sums**. It is at most the better expert's loss plus log(2) per block. Verify the identity with exclusive causal updates and a brute-force probability oracle. This permits exact regrading to the precision of the saved scores. First-token regrading uses the same identity with one token. Subtract the first loss from the full block total for the other 31 tokens. Validate all private receipt chains, panel identities and original scores before use. Do not treat these regrades as independently generated answers. The same block means are insufficient to compare a static per-token mixture, which needs separate token-level scoring.

Compute 10,000 paired draws of 59 documents with replacement within each domain at seed 42. Preserve every block and condition of each selected document. Report pointwise 95% intervals and all four domain changes. A method that only rescues direct copying, leaves no additional long-window advantage, weakens distant retrieval or lacks an efficiency check cannot be promoted as the long-context contribution. No scheduler actions, training control changes, sealed accesses or production claims.
