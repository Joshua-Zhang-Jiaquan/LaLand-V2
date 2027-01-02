# Do the bounded and full readers list the same repeated words?

The [bounded comparison](../sketch_trial/README.md) found a 0.317344-nat gap and 684 fewer correct words for R than for full contextual. We already know the descriptive split. Repeats account for a 0.342491-nat deficit and 694 fewer correct predictions. First occurrences favor R. Record this follow-up before measuring overlap with the contextual candidate list. It is an exploratory diagnosis on familiar development histories. Do not fit parameters here.

## Data and fixed forecasts

Use the same [accepted suffixes](../context_trial/README.md) at F2 step 11,778, seed 42. Use all 64 interleaved English, Chinese, math and QA histories in the original order, and all 256 targets after each 16,128-token prompt. Use the full-window L, S, F and R [forecasts](../sketch_trial/result.json). Here X denotes the **full 16K contextual reader**, called T in the [short-window study](../sketch_local/README.md). The [companion timing](../matched_increment/DESIGN.md) shares these inputs. All five readers see the same neural states. No additional corpus index or reference documents are in scope.

* Check source receipts, target digest, vocabulary, accepted order, checkpoint and old contextual predictions. Retain all previously verified bounded decisions and list membership flags. Validate every stored row against its private receipt and the public panel. Recompute contextual lists from the correct prefix with the original parameters. Require exact agreement of greedy correctness and maximum loss differences at most 0.000003 per target. Use the original losses for contrasts. The reconstructed list must also equal the original implementation on all 64 documents.
* A repeated token ID occurred strictly earlier in the same history. Independently derive this indicator from accepted IDs. Never count a future appearance, a duplicated posting or a reserved sixteenth native word as a listed candidate. For each bounded reader, listed means an explicit candidate for a logit correction, including the leading native candidates. For X it means a valid entry in its 62 observed-word columns. The other observed and previously unseen groups have positive probabilities but are outside X's explicit list. Check every valid column against the prefix vocabulary, reject duplicates and derive membership from the actual target **only after** computing the forecast.
* Some unlisted words can win. Retain every outcome, including native candidates on first occurrences. Conditioning on target membership is valid only as a diagnostic. A deployed selector cannot know this membership before prediction.

## Paired decomposition

For each bounded reader against X, partition repeats into four exclusive groups. The two readers can both list the correct word, only the bounded reader can list it, only X can list it, or neither can. Separately report repeats, first occurrences and all positions. Check the identity

```text
mean loss gap = sum over groups of mean(1[group] × (bounded NLL − X NLL))
hit gain      = sum over groups of mean(1[group] × (X correct − bounded correct))
```

Include first occurrences when reconciling the total. A contribution uses the total number of positions as denominator, even if one document has no targets in its group. A conditional NLL divides by the group count. Positive contributions favor X. Report greedy corrections and regressions on identical targets. Break down counts by domain. Every total must match the existing public results. Preserve the distinction between a word appearing in both lists and the two lists being identical.

Use 40 simultaneous two-sided 95% intervals. For each of the four bounded readers, measure each of the four disjoint repeat contributions and the difference between the both-listed and X-only contributions. Use both loss and greedy hit fraction. Resample 16 whole documents with replacement in each domain, sharing draws across all columns. Use [the registered stratified procedure](../width_trial/DESIGN.md), PCG64 seed 177313, 20,000 draws and the 95th percentile of the maximum absolute standardized deviation. Fixed effects remain descriptive. No other splits or domain-specific tests.

## Development decision

Use the loss contrast between both-listed and X-only for R. If the joint lower bound exceeds zero and the both-listed contribution itself has a positive lower bound, prioritize better scoring of already listed words. If the joint upper bound is negative and X-only has a positive lower bound, prioritize improving the candidate list. Otherwise keep both explanations open. Also display the hit comparison. If it clearly points in the opposite direction, retain both lines of work for accuracy and loss. Treat all four policy comparisons as descriptive clues about mechanism. List membership, the other candidates, fitted coefficients and allocation of residual mass are entangled. Only an experiment holding one factor fixed can isolate the value of the other.

## Interface

From `experiments/icml2027`, supply authenticated 64 × 256 arrays in interleaved order.

```python
from repeat_support import summarize, render
from repeat_support.paired import compare, table

groups = summarize(loss, hit, listed, repeated)
bands = compare(loss, hit, listed, repeated)
print(render(groups))
print(table(bands))
```

The first three arguments map L, S, F, R and X to FP64 losses or Boolean indicators. The last is a Boolean matrix. Neither reducer releases individual forecasts or case-level support.
