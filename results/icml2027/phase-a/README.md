# Can the pilot read a correct page?

[CPU results](attention-b4736.json) · [Reproduction](../../../experiments/icml2027/analysis_dev/README.md) · [Frozen source](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/578cd0f94c3893f122355314fcfd204bf2d8f713f5045c5adac62a46d1dab0f9)

The step-4,736 B checkpoint is sensitive to evidence. It still assigns low probability to these answers even with a forced correct page. This experiment uses the development split, 20 English and 20 Chinese documents, one binding per document and CPU BF16. A document supplies the same key/value query to all five conditions. We score the first four answer positions in a fully masked 32-position block after a 16,352-position prefix. The intervention changes the pages read by L after H has produced its plan.

| Read available to the model | Masked answer NLL ↓ | First-slot NLL ↓ |
| --- | ---: | ---: |
| Learned pair | 10.5416 | 10.4805 |
| Correct page plus shared companion | 10.4206 | 10.2636 |
| Wrong page plus shared companion | 10.5464 | 10.5039 |
| H plan only, all L history disabled | 10.7761 | 10.4508 |
| No L history, plan reset to initial seed | 12.4319 | 13.3625 |

Positive differences mean that the second condition has lower loss. Intervals are paired bootstrap percentiles over 10,000 document draws stratified by language. We independently recomputed every interval from the private per-document files.

| Contrast | Difference in nats per token | 95% interval |
| --- | ---: | ---: |
| Wrong minus correct | +0.1258 | [0.0702, 0.1881] |
| Learned minus correct | +0.1210 | [0.0652, 0.1804] |
| H plan only minus learned | +0.2345 | [−0.0439, 0.5287] |
| Reset minus learned | +1.8903 | [1.5066, 2.2697] |

The wrong-minus-correct point estimates were 0.1833 in English and 0.0682 in Chinese. The forced answer positions received 1.510% of total attention averaged over eight layers, ten query heads and four answer queries. The same offsets in the wrong page received 1.183%. Attention mass alone cannot establish that the correct tokens were copied.

The correct page helps under intervention. Its four-token masked loss remains high, and disabling L's history alone yields an interval that includes zero. Next, separate the influence of answer and router loss normalization, then measure both live routing and generation. No inference about scaling, matched causal perplexity or 524K recovery follows from this development probe.

## First H100 replay

Each job used eight H100s in BF16 and two fresh bindings per document. The first binding uses the historical seed. There are 80 paired trials on 40 independent development documents. The intervals resample documents within language after averaging the two bindings. These trials overlap the CPU probe, which makes them a reproducibility check.

The [B-4,736 diagnostic](diag-b4736.json) found the target region in 3 of 80 intact probes. The target made the shortlist three times and entered the selected pair once. The live model and forced-correct control each produced zero exact four-token answers. Wrong minus correct masked answer NLL averaged **0.1173 nats per token**, with 95% interval **[0.0738, 0.1648]**. The low retrieval rate and failed forced generation both need attention.

The [A-128 replay](diag-a128.json) reproduced all historical region, page, first-token, exact, removal, update and unrelated-answer outcomes over the 40 original bindings. The maximum absolute first-token loss difference was 0.000012 nats. The wrong-minus-correct NLL contrast was −0.00008 with interval [−0.00028, 0.00012]. A matched B-128 run is required to compare weighting choices.
