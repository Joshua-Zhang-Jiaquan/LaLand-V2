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

## Matched A/B replay and later B

[B-128](diag-b128.json) also reproduced the original categorical outcomes on all 40 documents. Its largest first-slot NLL deviation was 0.000050 nats. The corresponding CPU interventions are [A at 128](attention-a128.json) and [B at 128](attention-b128.json). CPU and GPU use different numerical kernels. Only the GPU trials enter the matched estimates below.

| Frozen checkpoint | Region hits / 80 | Shortlist hits | Selected hits | Answer NLL | Correct-page advantage | Correct-page exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 128 | 4 | 2 | 0 | 10.7574 | −0.00008 | 0 |
| B 128 | 5 | 2 | 1 | 10.8567 | +0.00118 | 0 |
| B 4,736 | 3 | 3 | 1 | 10.7242 | +0.11731 | 0 |

[Paired analysis](paired-pilot.json) verifies the intact, removed, updated and unrelated prompts and targets against their original digests. The corrected-page advantage is the loss for a forced wrong read minus the loss for a forced correct read. Its B-minus-A change at step 128 was +0.00126, 95% interval [−0.00019, 0.00308]. The later B checkpoint gained 0.11613 over B-128 [0.07221, 0.16392]. The change in live answer NLL was −0.13257 [−0.36511, 0.07978]. Increasing sensitivity to forced evidence did not establish better live answers.

A reader limited to copying from the selected distant pair would find all four required token IDs in 0, 1 and 1 cases respectively. Correct answer copying therefore needs a better router as well as a better decoder.

## Causal language prediction and 512 fresh linked answers

[Serial H100 evaluation](score-pilot.json) used identical 256-token suffixes on 64 documents in each of English, Chinese, mathematics and QA. For each prediction the diffusion decoder sees only earlier clean tokens plus masks. Each point covers 65,536 predictions. The 4K and 16K lengths include the scored suffix. Intervals use 10,000 within-domain paired document draws.

| Checkpoint | 4K causal NLL | 16K causal NLL | 4K minus 16K | Linked causal NLL | All pages found | Live / forced exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 128 | 7.7964 | 7.8010 | −0.00458 | 7.6696 | 0/512 | 0 / 0 |
| B 128 | 7.6490 | 7.6534 | −0.00443 | 7.6444 | 0/512 | 0 / 0 |
| B 4,736 | 5.1979 | 5.2223 | −0.02442 | 6.9102 | 0/512 | 0 / 0 |

At equal positions, B-128 reduced 16K causal loss by 0.1476 nats versus A-128 [0.1175, 0.1791]. Within B-4,736, increasing available context from 4K to 16K **increased** loss by 0.02442 [0.01829, 0.03050]. The direction was the same in every domain. The observed benefit of length adjustment over A does not imply useful long-range context.

The linked development panel covers 32 different documents, four tasks, 1,999 answer tokens and 768 required pages. B-4,736 retrieved none of those required pages. Its forced-correct advantage over forced-wrong on linked causal NLL was 0.06919 [0.05596, 0.08400]. The model still failed to generate an exact answer. The repair study separates objective normalization, retrieval supervision and learned copying from the already selected pages.

## Synthetic training check

A separate 512-position synthetic task uses 16 possible values represented by four repetitions of one ID. This is deliberately easier than the development tasks. Every training update uses eight fresh synthetic streams. The same 128 additional streams are used for each development check. The tiny decoder trains only on the synthetic answer targets with a router coefficient of 0.25. Each model receives 400 updates, 1,638,400 total positions, on CPU.

| Training signal | Parameters | Selected hits | Exact generation | Exact with forced page |
| --- | ---: | ---: | ---: | ---: |
| [Gain labels](tiny-gain.json) | 44,704 | 0/128 | 3/128 | 3/128 |
| [Evidence labels](tiny-evidence.json) | 44,704 | 128/128 | 6/128 | 6/128 |
| [Evidence and two tied latent updates](tiny-loop.json) | 46,080 | 128/128 | 6/128 | 6/128 |

The supervised router learned this artificial lookup, while generation remained near the one-in-sixteen guessing rate. This is a diagnostic on a tiny, repetitive task. It does not predict the real model's ability to use natural documents. See the [analysis scripts](../../../experiments/icml2027/analysis_dev/README.md).

## Sensitivity to page choice and token position

In the [same recorded H100 interventions](paired-linear.json), mean live minus linear-only four-position masked NLL was +0.00003 at A-128, −0.03685 at B-128 and **+0.24153** at B-4,736. The last paired 95% document interval is [+0.14735, +0.33415] over 10,000 draws. The linear-only intervention changes recent and distant reads together. These observations motivate separating page selection from decoding. They cannot identify which read accounts for the effect or establish a next-token advantage.

The new [copy path](../../../experiments/icml2027/architecture/copy_read.py) mixes vocabulary probability with a learned pointer restricted to two selected historical pages. It starts with 1% copy probability when pages are available. We trained for 400 updates on the same synthetic streams as above and evaluated with the head enabled and disabled at the same weights. The shifted test rotates each non-query 16-token page by one to four slots. Key and value move together, while the query and correct output stay unchanged.

| CPU synthetic run | Parameters | Correct page | Exact | Head disabled | Shifted page hit | Shifted exact | Shifted, disabled |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Pointer only](tiny-copy.json) | 52,961 | 128 | 123 | 3 | 121 | 73 | 3 |
| [Pointer and two tied state updates](tiny-copy-loop.json) | 54,337 | 128 | 128 | 10 | 126 | 39 | 10 |

All counts are out of 128. Both models achieve high accuracy on the familiar layout. The shifted drop persists even when retrieval remains accurate. The task repeats a single symbol four times, and the models differ in parameter count. We have no evidence here of robust copying on four distinct tokens, a causal advantage for iteration, or an improvement on Nex.

## End of the original 16K curriculum

B finished step 8,834 after 4,631,290,880 positions. The [training history and gate](endpoint-8834.json) reproduce the stored hold. The last 100 regular updates ran at a median 417,666 positions/s on eight H100s. A single shorter adjustment used 15,936 positions per row. Mean GPU activity and board use over the final 30 minutes were 96.75% and 92.63% (73.78 GiB per card). These are device samples. They cannot establish arithmetic utilization.

| Language | Region hits out of 20 | Required page | Exact | Exact after evidence removal | Short masked CE change since step 128 |
|---|---:|---:|---:|---:|---:|
| English | 0 | 0 | 0 | 0 | −12.59% |
| Chinese | 1 | 0 | 0 | 0 | −13.76% |

The gate requires 14 region hits and two net exact answers in each language. Both failed. Short CE improved in the other two domains too (math −15.68%, QA −20.83%). The original pilot remains held at 16K.

### Causal scoring

The [paired endpoint replay](score-pilot-16k.json) uses the same 256 suffixes as [earlier B](score-pilot.json). Lower NLL is better. A positive short minus long difference favors more context. Intervals use 10,000 draws of documents within domains, at one training seed.

| Metric in nats | B at 4,736 | B at 8,834 | Change [95% interval] |
|---|---:|---:|---:|
| Text at 4K | 5.1979 | 4.5221 | −0.6758 [−0.7076, −0.6452] |
| Text at 16K | 5.2223 | 4.5562 | −0.6662 [−0.6970, −0.6364] |
| Short minus long | −0.0244 | −0.0340 | −0.0096 [−0.0188, −0.0002] |
| Linked answer tokens | 6.9102 | 6.8262 | −0.0839 [−0.1609, −0.0082] |
| Linked first tokens | 8.3111 | 8.5879 | +0.2768 [+0.1433, +0.4152] |

Text prediction improved at both lengths. At the final checkpoint the 16K prefix made prediction worse in every domain. Full-context perplexity was 95.22 versus 92.03 at 4K. These scores are causal. The 6.4689 masked CE measures a different task.

The linked panel has 32 documents across two languages and four tasks. Resampling keeps each document's 16 questions together. No required pages were found out of 768, and neither live nor forced evidence yielded a complete answer in 512 questions. Answer NLL averages the 1,999 answer tokens with preceding gold tokens exposed. First-token NLL scores the start of each answer. Later answer tokens accounted for the improvement.

### Causal and masked interventions answer different questions

The [masked H100 replay](diag-b8834.json) uses two bindings of each of 40 single-key documents. It selected one correct page in 80 trials. The correct page reduced four-position masked NLL by 0.2603 relative to a wrong page [0.1531, 0.3870]. The [paired increase since update 4,736](paired-endpoint.json) was 0.1430 [0.0470, 0.2519]. No complete answer was recovered. A separate [CPU BF16 check](attention-b8834.json) on the first binding only found a reduction of 0.3104 [0.1714, 0.4720]. These results show sensitivity to the supplied page. They do not establish accurate copying or a long-context advantage.

The [synthetic comparison](../../../experiments/icml2027/architecture/tests/CONTENT.md) changes the page order and location of the value. A reader trained to match content solved both alterations on toy inputs. Moving the query itself earlier erased the gain. Keep the frozen-reader counterfactual separate from selection and from the primary learned pointer.
