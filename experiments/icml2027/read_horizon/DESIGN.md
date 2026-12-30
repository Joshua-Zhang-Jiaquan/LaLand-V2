# Where does the 16K language cost enter the read?

## Question and status

[The original S17 CPU comparison](../../../results/icml2027/screens/SHARED.md) observed **+0.011724** nats per token at 16K versus 4K on matched suffixes. [Changing distant block order](../../../results/icml2027/screens/CONTEXT.md) left considerable uncertainty. A shorter prefix changes several operations together. This exploratory intervention asks which parts of the *read* reproduce the difference with the long encoding held fixed. The parent scores are known. Freeze this design before running the new interventions. Use only the existing natural development panel. No optimization, accelerator, new data, confirmation, test, standalone 524K job or nomination.

Use the frozen 199,690,785-parameter S17 lexical model, seed 42 at step 512, SHA-256 `769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572`. Authenticate its sidecar and the [earlier aggregate](../../../results/icml2027/screens/shared-text.json), digest `d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0`, plus the ordered, sealed native text packet behind it. Keep the model's trained pointer. Do not add a copy gate, mix raw addresses into logits, swap weights, rerank the original conditions or change the training branch.

## Fixed counterfactuals

Use the same 256 documents, 64 each for English, Chinese, math and QA, in the original 128 pairs. Score the last 256 tokens in each 16,384-token input using the original causal mask at every position, CPU BF16, one thread, FP32 vocabulary loss and FP64 aggregation. All four counterfactuals use the same encoded history, absolute positions, final hidden state, clean K/V archive and latest 16-token page at each of the eight boundaries. Only vary the two horizons below. Recent means the fixed final 4,096-token **span**, starting at position 12,288 or page 768, with access only to its visible part. The number of visible recent tokens grows from 3,840 through 4,064. This avoids a moving cutoff relative to the original shorter input.

| Cell | Additive linear state used by plan and corrected background | Two historical lexical pages and trained pointer |
|---|---|---|
| FF | All visible positions | Search all visible positions |
| RF | Visible recent span | Search all visible positions |
| FR | All visible positions | Search visible recent span |
| RR | Visible recent span | Search visible recent span |

Also retain **S** as the paired recorded 4K native reference. It has its own encoder, shorter offsets and numerical history. RR can still encode older information through the encoder, the final hidden state and the page representations. RR minus S is an unexplained residual. Do not interpret that residual as a pure position or encoder effect.

For the recent linear arm reconstruct the sum of the original additive page writes from the retained K/V archive, including the mass channel, before subtracting anything. Do not obtain it by differencing two long prefix sums. Keep full-state behavior exactly when requested. The background excludes the latest page and each selected historical page **only if included in that arm's sum**. A far selected page in RF remains available through exact attention and copy. Removing its contribution again would create a negative residual. Compute background token counts from the same membership rule. Include the resulting count-based attention adjustment in this intervention. No claim about an isolated weight or decay coefficient follows.

Regenerate both lexical pairs using only raw pages visible at each boundary. Check both against the native packet after translating shorter indices to 16K coordinates. Verify all 16K native and inactive-slot per-document sums against the original CPU replay to within 1e−7 nats. Check recent-state reconstruction, background partitioning, one-block prefix isolation, pair identity, archive immutability and exact equivalence on unchanged pairs. Require finite values and nonnegative feature mass up to declared numerical tolerance. Keep the eight causal targets distinct from model inputs available at a boundary. No labels may enter the choice of state or pages.

## Estimation

The primary is **FF minus RF mean causal NLL**, in nats per token. Positive means removing older additive writes from this read helped with the original page search. Also report FF minus FR, FF minus RR, FR minus RR, RF minus RR, the interaction FF minus RF minus FR plus RR and the residual RR minus S. Show the exact accounting identity with the two average marginal contributions. The linear term is half the sum of FF minus RF and FR minus RR. The lexical term is half the sum of FF minus FR and RF minus RR. Together with RR minus S these terms must recover FF minus S. This is a decomposition of specific interventions. It does not assign independent causal mechanisms to training.

Report all four domains, paired wins and losses, and the counts of blocks changing either page together with lost or retained distant-page access. Separate affected from unaffected blocks for page effects. Keep conditional denominators explicit. Use 10,000 equal-domain paired document bootstrap draws with NumPy PCG64, seed 20261230, and pointwise 95% percentile intervals. Preserve all eight blocks of each sampled document. Cross-check the main interval and decomposition using an independent implementation. No extrapolation to other checkpoints, languages or context lengths. A positive lower bound would motivate a separate check of the implicated mechanism on distant bindings before any proposal to reduce a context horizon. No observed sign can directly change a registered candidate.
