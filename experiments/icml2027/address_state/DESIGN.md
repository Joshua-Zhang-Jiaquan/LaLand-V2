# Can the last chosen read help choose the next one?

**31 December 2026.** The [frozen cue selector](../cued_gate/LATE.md) improved late ordinary prediction over native F2. Its advantage over the 4K crop is uncertain. Its four-token-only control also loses arithmetic evidence. The [within-block calibration](../stable_transfer/README.md) makes a small improvement to the pointer but does not change where the model looks. This evaluation asks whether a single scalar can improve upcoming page choices. It fixes the rule before computing its outcomes and uses only the original development archives. There is no new data selection, fitting, hardware reservation or change to training.

## Single-readout policy

Use F2 at step 8,834. At each block the reader has a native ranking and its existing prefix-only alternative from the cued selector. A choice is needed only if a native remote page lacks either type of lexical support. Preserve every local-only and cue-supported native choice. In particular, a contiguous eight-token match continues to protect a page even without a terminal match.

At the start of the 256-position suffix initialize one scalar s to zero. Before decoding a block, if an unsupported remote pair would be replaced by the cued selector, keep it instead when s is strictly positive. A tie uses the cued selector. Use just the selected readout. After the block has been observed, define

```text
gain = summed vocabulary-only loss − summed trained pointer-mixture loss
score = tanh(gain / 2)
direction = +1 for a selected native pair with a remote page
            −1 for a replacement by local addresses
             0 for an unchanged local-only pair
s_next = (s + direction × score) / 2
```

The signed, bounded score favors retaining the source of a helpful copy prediction. It can confuse local matches in a mixed pair with remote evidence. There is no observation of the rejected prediction. The vocabulary-only loss uses the logits and normalization of the selected readout. No new hidden-state projection or vocabulary pass is required by the rule. Any realized computational saving would need measurement. The full prefix writer uses the same clean teacher-forced tokens regardless of the branch. State is local to a document. Test current-block and future-label isolation and perturb rejected outcomes.

## Comparisons and stopping rule

Use all 236 previously measured documents with the same 59 per domain, eight blocks of 32 targets and original full and cropped histories. Primary is cued minus state-policy NLL per target. Report the native, short and terminal-only controls. Compare with the immediate previous score alone to isolate whether retaining the scalar helped. Apply the same fixed rule to F1 at step 8,834 and F2 at step 2,048. Retain all first slots and report the rest separately. Pair draws of whole documents within each domain, 10,000 draws at seed 42. Produce two-sided percentile intervals and counts of documents that improve or worsen. Intervals reflect a single training seed and reused development panel.

A credible repair requires positive lower bounds against the cued, native and cropped baselines on late F2, and an improvement over the previous-score control before crediting the recurrent state. A failure stops this policy here. A positive result still requires a direct sequential decoder replay, matched retrieval checks, independent validation and device timings. Do not tune state weights on failures.

## Information controls

On the same archives also compute the following descriptive comparisons. Neither is a cheap implementation. First, choose native when its cumulative loss on earlier blocks is lower than the cued branch, observing both branches after each block. Second, compute the equal-prior sequence mixture of those two experts. The latter updates model probabilities after every token. Its cumulative loss for a complete suffix is minus the log mean of their two likelihoods. This gives an exactly computable ceiling on its regret versus the better static branch for the entire suffix, log(2) nats. Compare both to the new single-readout policy. Report a second mixture of the actual cropped reader and the cued reader as a control on usable context, with independent histories. The use of both predictions precludes a single-readout cost claim.

This offline analysis cannot infer free-running performance or prove a longer effective context. The 65K future training members, held-out evaluation and new direct-state panel are excluded.
