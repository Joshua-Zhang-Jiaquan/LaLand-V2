# Does the reader distinguish edited answers even when its favorite digit is wrong?

This exploratory follow-up starts after reviewing F1 and before completion of the paired F2 summary. It regrades the [fixed 262K arithmetic families](../sums_262/DESIGN.md) at step 11,650. The [first-error analysis](../digit_loss/DESIGN.md) asks where greedy generation fails. Here the question concerns sensitivity to the two edits after removing any common preference for particular answer digits.

## What information the scorer gets

Each family has four prompts that differ at two remote digit positions. The four correct leading digits are distinct. The reader already made its predictions without labels or page hints. The offline scorer now receives the set of correct leading digits and the fact that each is used exactly once. Use only the archived first-token log probabilities. Keep the 40 families, both readers, and every intervention. No inference, new prompts, training, model selection or held-out use.

For one family form $L_{ij}=\log p_i(y_j)$ from the four prompts and their correct first digits. Each permutation $s$ has score $S(s)=\sum_i L_{i,s(i)}$. Report the loss $\log\sum_s\exp(S(s)-S(\mathrm{id}))$ for the true assignment. Split top credit equally among maximizing assignments. A uniform predictor has loss $\log 24$ and credit $1/24$. Any additive row or column term cancels from the comparison in real arithmetic. In particular, a shared preference for one digit can make four individual predictions poor while leaving assignment loss unchanged.

The conditioning is important. Independent draws from the four predictive distributions, conditioned on producing that set of four leading digits, induce this assignment distribution. The logits need not be calibrated. The score cannot measure the ability to discover the set, complete the other digits, or answer an individual question unaided.

## Which edit matters

For each pair $i,j$ differing in one operand let $a=L_{ii}-L_{ij}$ and $b=L_{jj}-L_{ji}$. With $h(x)=\log(1+\exp(-x))$, compare the restricted binary loss $[h(a)+h(b)]/2$ with $h((a+b)/2)$. Their gap is nonnegative by convexity. Subtracting $(a-b)/2$ from the first margin and adding it to the second minimizes that binary loss over such shifts. This centering uses the answer pair. It cannot be deployed on a single unseen example. The gap includes any asymmetry of the two margins. It cannot locate the cause of the asymmetry.

Measure mean margin, assignment credit, binary loss, centered loss and gap separately on each of the two axes, averaging the two edges per family. Award a half for exact pair ties. Reconcile the margins against the original analysis. The two-way assignment loss would be $h(a+b)$, distinct from the centered loss above.

## Comparisons

Use whole families as units, with 20 English and 20 Chinese. Show live F1 and F2 and their six recorded modes including the live condition. Compare F2 with F1 and each live reader with each disabled-path control. Positive gains mean higher credit or lower loss in the first condition. Report signed changes in the gap separately without making smaller asymmetry a success criterion. Use 10,000 paired resamples stratified by language from PCG64 seed 42. The training seed is also 42. The intervals condition on one reused panel and one seed and have no multiplicity correction. Treat small differences from stored precision cautiously. Archive only aggregates.

If assignment evidence survives common digit preferences, a future training study could compare the ordinary loss to the same loss plus a paired assignment term at the first different token. Such a study would need separate training-only pairs with identical local contexts and full token loss in both arms. This analysis authorizes no change to a recipe.
