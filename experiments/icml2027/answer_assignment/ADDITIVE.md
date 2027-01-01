# Do the two edits combine additively in the reader's scores?

This **post hoc** diagnostic follows the [assignment result](TABLES.md). It only regrades the recorded first-token scores. It asks how well one can reconstruct the scores for a missing combination of operand edits by adding the effects visible in the other three. It does not rerun the models or consume benchmark cases.

In each development family let $s_{ij}$ be the vector of ten log scores for a digit, for $i,j$ in $\{0,1\}$. These are the two choices of the hundreds digit of each operand. All other tokens, including the two lower digits of each operand, are fixed. The carry into the hundreds column is constant **within** this family. This panel cannot tell us whether changes in those lower digits would cause the reader to recompute the carry correctly.

Fit an additive score separately to each candidate digit. The fitted score is the mean of the two entries at that x level plus the mean at that y level minus the grand mean. This removes a signed interaction residual $r_{ij}=(s_{ij}-s_{i,1-j}-s_{1-i,j}+s_{1-i,1-j})/4$. Compare three vectors.

1. **Live** uses the stored score $s_{ij}$.
2. **Projected** uses $s_{ij}-r_{ij}$. It includes all four prompts in the fit.
3. **Held cell** uses $s_{i,1-j}+s_{1-i,j}-s_{1-i,1-j}$. This excludes the cell being reconstructed and equals $s_{ij}-4r_{ij}$. The four fits reuse the same data. No prompt is an independent generalization set.

Normalize over ten digits before measuring KL divergence from the live distribution, correct-digit loss and top accuracy with ties split. Each vector has its own arbitrary offset, which cancels. Repeat the answer-set matching score with the **four known correct leading digits** as before. The held-cell score uses three model outputs per reconstructed prompt. Neither reconstruction is a single-prompt inference method.

For any path $s-tr$ these negative log likelihoods are convex functions of $t$ as log-sum-exp of affine differences. For assignment, use the 24 permutations. For KL, average digit loss under the fixed live probabilities and subtract their entropy. Therefore the change from live at $t=4$ is at least four times the change at $t=1$. Check this identity as an inequality in the aggregate replay.

An additive log score can be perfectly accurate even when a calculation uses both inputs. For example, a score proportional to $-(d-x-y-c)^2$ for candidate $d$ and fixed carry $c$ reduces to a digit preference and additive terms in $x$ and $y$ plus a row constant. Conversely, a large interaction could be harmful or caused by numerical precision. The test describes scores on these edits. It does not identify an algorithm or prove that the model can compute a sum.

Keep both readers, all six recorded modes and all 40 families. Report losses in nats. Report live minus reconstructed losses and reconstructed minus live credit, using 10,000 paired family draws stratified by language with PCG64 seed 42. Keep training seed 42. The intervals are pointwise and conditional on these inspected backgrounds. Publish only aggregates.
