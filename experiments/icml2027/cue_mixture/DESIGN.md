# A bounded alternative to replacing the cue

The [intermediate cue](../relay_alignment/DESIGN.md) changed just 12 of 1,888 ordinary development blocks and raised causal NLL on 11 of them under both 2,048-step readers. For F2 the cost was 0.00096909 nats per target across 60,416 targets. Hard replacement is risky. Can a small causal state preserve flexibility without another decoder pass?

## Registered proposal

Use the frozen adaptive-unigram addresses and the same eligibility as before. For every eligible 32-token output block there are two hypotheses for continuation, A for the ordinary cue and B for the intermediate cue. Each starts with mass 1/2. Neither changes the committed prefix, selected page order, decoder history, learned weights, K/V set or lexical index. Ineligible blocks keep exactly the original predictive distribution. Do not fit a threshold or optimize the initial mass on development outcomes.

For slot t, let a and b be the cumulative log probabilities of all previous visible output tokens under A and B. The mixture weights are softmax(a,b). Combine the two distributions with these weights **before** predicting the next token. Only after prediction update a and b with the log probabilities of the next observed token in teacher forcing, or the actual emitted token in deployment. Reset the weights at each new block. The fixed-weight control always uses 1/2, even after observing a token. Both methods must give the same first prediction.

For any fixed continuation y of any length through the end of the block, the causal product telescopes to

```text
P(y | prefix) = 0.5 P_A(y | prefix) + 0.5 P_B(y | prefix).
```

The cumulative loss is therefore at most the better of the two *whole-sequence* losses plus log 2 nats. This inequality applies per active block and to either single hypothesis, including a partial answer. It gives no similar guarantee on exact greedy accuracy, the best per-token path or a different retrieval policy. On the earlier 236-document panel, the maximum increase relative to the same adaptive reader is 12 log(2) / 60,416 or about 0.000138 nats per token in real arithmetic. Report worst numerical residuals. Retain all negative findings.

## Computational constraints

Share a single decoder pass for each prefix. Compute the second pointer adjustment from the same hidden state and the alternative cue. The vocabulary projection is shared. Use a normalized two-channel calculation over the same 32 pointer positions. Check equality against explicit two-distribution mixing, including duplicate IDs, inactive slots, masked padding, extreme odds, resets, target-only loss and gradient agreement. Training with fully observed causal blocks can sum each channel's target log probabilities and mix once. An independent implementation must verify strict prefix isolation and agreement with the sequential update before any claims of efficiency. Do not claim a wall-clock gain without timing.

## Measurements

1. Recheck both model checkpoints F2 then F1 at 2,048 on the same 236 documents and the same 60,416 causal targets. The primary language comparison is mixture minus A loss over all targets. Contrast fixed weights and the hard intervention. Require the previously observed hard differences again. Inactive blocks contribute zero and the full denominator.
2. At these same checkpoints evaluate all 128 linked two-hop questions under A, B, sequential weights and fixed weights. Keep the original address ordering. All 384 other linked questions previously had zero eligibility. Verify that condition against the full panel. Report free-running exact and first-token success, stale errors where applicable, and causal loss separately. Score all queries with no filtering on routing success. Retain the eight-document language-stratified bootstrap, 10,000 draws at seed 42.
3. Keep the [synthetic crossover](../relay_transfer/DESIGN.md) as a separate stress test for the first checkpoint. Also report whether posterior updating reduces high-confidence errors on broken and ambiguous links. No negative condition receives an invented correct answer. Do not choose a new prior, model or generator using this panel.

The proof is a standard Bayesian mixture argument. Its use here tests whether a latent choice of source alignment can protect ordinary language at low additional cost. It does not establish a new general theorem, an improvement to learned memory, or a reason to scale.
