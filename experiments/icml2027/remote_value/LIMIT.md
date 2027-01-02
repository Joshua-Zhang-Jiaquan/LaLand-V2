# What the previous panel already rules out

[Protocol](DESIGN.md) · [Previous results](../archive_calibration/result.json) · [Verification](table.py)

**The combined gain criterion cannot pass on these histories.** This follows from the published recent-only control, before calculating any changed-value predictions. The purpose of this replay is to find out whether the successor at an already retrieved location matters to the next prediction. The recent-only policy, estimand, resampling and decision rules remain fixed. A gain over an intentionally wrong word by itself does not show that retaining distant entries is useful.

## A check on the uncertainty calculation

Both studies use the same recent-only pair effects and the same 10,000 within-language bootstrap draws. Their joint families differ. We can bound the new simultaneous interval from the earlier **marginal** quantiles alone, together with the three-pair sensitivity.

Let $m$ be Recent minus intact loss, averaged over the twenty pairs. The published mean is 0.1022690015. Eight pairs are positive. Removing the largest three leaves a mean $t$ of −0.0036888749 on the remaining seventeen. The removed effects sum to $20m-17t=2.1080909028$. Every draw is the average of two resampled language means. Each mean is at most that language's largest pair effect. Those two maxima are distinct pairs and the third largest effect is positive. Therefore no draw can exceed $U=(20m-17t)/2=1.0540454514$.

Number the sorted bootstrap means from 0 to 9,999. With linear quantiles and the published 2.5th and 97.5th percentiles, we obtain the following bounds.

- Observations 0 through 249 are at most −0.0046075024. Their absolute deviations from $m$ are at least 0.1068765039.
- The upper percentile is $0.975 x_{9749}+0.025 x_{9750}=0.3100655021$. Since $x_{9750}\le U$, observations 9,749 through 9,999 are at least 0.2909890931. Their absolute deviations are at least 0.1887200916.

There are at least 501 such draws. The 95th percentile of absolute deviations interpolates between positions 9,499 and 9,500. Both must be at least 0.1068765039. Recent has nonzero scale. Taking the maximum of the standardized deviations across contrasts on every draw and then multiplying by Recent's scale can only increase this lower bound on its interval radius. Its lower endpoint is therefore at most −0.0046075024, up to rounding.

## Consequence

The [verifier](table.py) checks this inequality before accepting any band with three positive exclusions. It cannot recover all private resamples from public summaries. An authenticated replay is still required. The Exact, Short and Both immediate effects are open questions. The known limitation of Recent applies even if every immediate effect is favorable.
