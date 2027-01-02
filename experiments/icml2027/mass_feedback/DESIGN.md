# Can a small predictive state protect probability for words outside the shortlist?

## Motivation and limits

The [retrospective split](../history_strata/DESIGN.md) on the original F2 checkpoint exposed a penalty on words absent from the accepted history. The complete contextual reader beat calibrated copy by 0.40072 nats overall, while giving up 0.56982 nats **within** those 1,240 positions. We know these results. We have not scored the adjustments below. Freeze the procedure before extracting the additional grouped probabilities. This is adaptive method development on a familiar 64-document panel. Retain all variants. Use no sealed data and take no promotion decision.

The objective is better next-token probabilities with a fixed amount of additional work. Keep the decoder parameters, learned scores, support, search, feature generation and all earlier read rules fixed. Only the last normalization changes. There is no extra hidden-state or vocabulary pass. The original contextual search still scans the prefix. Report its cost separately from the incremental state. The state does not create new addresses or change any odds within a group.

## Inputs and timing

Use both complete readers from [the matched replay](../context_trial/README.md), contextual and separate address. Reproduce their archived losses and hits before fitting or applying any adjustment. For each forecast, recover the normalized probability mass, highest probability and greedy tie priority of each of three disjoint groups.

1. The 62 listed slots, excluding empty slots.
2. Other seen words.
3. Words never observed in the prefix.

Only the final probability law, group membership rules and tie order are available to the prediction function. The accepted token, its group, the label loss and correctness enter only after the state has produced a distribution. The unadjusted path must reproduce every next-token loss and hit. At the first target of each document reset all state. Update after each of the 256 accepted targets, including the last one. The remaining group probabilities must sum to one. If an event has prior probability zero, every adjusted version must keep zero mass on it. Reproduce the original group tie order with the winning slot's original priority. Include the effects of floating-point ties in the checks.

## Binary state

For a native binary split with first-child probability p, expert k predicts

```text
a(k) = 2^k p / (1 − p + 2^k p)
k = −3, −2, −1, 0, 1, 2, 3
prior = (1, 1, 2, 8, 2, 1, 1) / 16
```

Average the seven probabilities using the current posterior. Compute the complementary event with its own numerator to avoid cancellation. For a causal update, multiply the weights by the predicted likelihood of the accepted child and normalize in log space. An unvisited node receives no update. A deterministic split supplies no information. A path with zero parent mass has no effect on the law. Never replace a prediction with a hard choice of expert.

Report the following policies against the same original output.

| Name | Rule |
|---|---|
| Original | Preserve all three probabilities |
| Static tree | Use the fixed prior at both splits on every target |
| Listed | One learned split between listed and all residual mass |
| Novel | One learned split between unseen and all seen mass |
| Tree | Apply the listed split, then split its residual between unseen and other seen words |

Each learned split means a causal posterior over the seven fixed experts. The static comparison has the same momentary probability smoothing as a freshly reset tree. Preserve the exact log-probability ratios inside each of the three groups. The binary Listed policy also applies to a bounded reader that supplies only the mass and peak of its listed and residual groups. That transfer requires its own comparison and is outside the original primary family.

## Numerical and causal checks

The posterior carries seven FP64 values per node, 56 bytes, or 112 bytes for Tree, before lineage metadata and temporary arrays. A two-node Bayesian mixture gives at least one quarter of the original likelihood for every accepted sequence. Its cumulative excess loss on any document of length T is at most log(4), or log(4)/T per token, assuming unchanged base forecasts under the same accepted history. For one node the corresponding bound is log(2). Check every document against its bound and independently enumerate the 49 expert paths on generated examples. Verify the exact posterior identity and both loss and greedy predictions against a small full vocabulary. Check no dependence on labels at or after a prediction, no update at an unvisited node, score normalization, zero-mass groups and stability under extreme scores.

## Reporting

Use the paired document procedure in the [width design](../width_trial/DESIGN.md), seed 177313 and 20,000 domain-stratified bootstrap draws. Estimate the following five gains per base reader. Loss gains are left minus right in nats per target. Accuracy gains are right minus left in percentage points. One simultaneous family covers all ten contrasts for each metric, separately.

- Original versus Static tree.
- Original versus Listed.
- Original versus Novel.
- Original versus Tree.
- Static tree versus Tree.

Report all estimates, domain means, corrections, regressions, and the loss contribution of each [history group](../history_strata/DESIGN.md). Report the empirical unseen rate and predicted unseen mass, plus the between-group and conditional components of log loss. Also report posterior state bytes, scored targets and incremental CPU time without treating offline arrays as serving measurements.

Require both a positive simultaneous lower bound and at least 0.002 nats for Tree over Original to count as a useful loss gain for that base reader. Require a positive simultaneous lower bound over Static tree to attribute a gain to learning from prior accepted outcomes. A change in previously unseen words alone cannot decide. Always disclose opposing movements in greedy accuracy and unseen loss. A failure to improve is informative about what an output state can fix.
