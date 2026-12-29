# Which weights should train the reader?

The preregistered development rule selected **a1r1-w5** out of six objective recipes. The ranking uses the 40-document single-key panel and 256 text documents, all at update 512. A recipe is eligible only when short-context masked CE stays within 2% of a0r0 on every domain. Eligible runs are ordered by net exact, linked first-token loss and then text block-start loss.

![Paired development effects and per-domain short CE](objective.svg)

For a1r1-w5 minus a0r0 the linked first-token change was -0.0335 [-0.2203, +0.1100] and the text block-start change was +0.0379 [+0.0143, +0.0608] nats. The ranking determines the next diagnostic recipe. A useful language improvement still requires separate evidence.

Every run used 199,635,840 parameters, seed 42, 268,435,456 positions and 8 H100s. All runs followed the same optimizer horizon. The two flags turn on separate answer and routing normalizers. Both coefficients are attenuated by 16,384 in a0r0. The suffix gives the answer weight in percent.

## Development selection

| Recipe | Masked CE | Block-start NLL | Worst short change | Regions | Pages | Net exact | Linked first NLL | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [a0r0](obj-a0r0-s42.json) | 7.4653 | 7.2475 | +0.00% | 1 | 0 | 0 | 10.1701 | yes |
| [a0r1](obj-a0r1-s42.json) | 7.4664 | 7.2715 | +0.13% | 0 | 0 | 0 | 10.1841 | yes |
| [a1r0](obj-a1r0-s42.json) | 7.6126 | 7.4596 | +3.79% | 3 | 1 | 0 | 10.3675 | no |
| [a1r1](obj-a1r1-s42.json) | 7.4823 | 7.2975 | +0.72% | 0 | 0 | 0 | 10.1677 | yes |
| [a1r1-w5](obj-a1r1-w5-s42.json) | 7.4596 | 7.2855 | +0.25% | 0 | 0 | 0 | 10.1366 | yes |
| [a1r1-w10](obj-a1r1-w10-s42.json) | 7.5821 | 7.4326 | +2.64% | 2 | 0 | 0 | 10.3387 | no |

Region, page and net counts use 40 cases. Net exact subtracts exact recovery with the evidence removed. Block-start NLL scores the first token of each of eight masked blocks per text suffix.

## Paired loss effects

| Contrast | Masked CE | Block-start NLL | Linked first NLL |
|---|---:|---:|---:|
| answer_main | +0.0816 [+0.0680, +0.0969] | +0.1190 [+0.0948, +0.1449] | +0.0905 [+0.0213, +0.1615] |
| router_main | -0.0646 [-0.0759, -0.0542] | -0.0691 [-0.0879, -0.0504] | -0.0929 [-0.2246, +0.0219] |
| interaction | -0.1314 [-0.1523, -0.1103] | -0.1862 [-0.2246, -0.1460] | -0.2138 [-0.3646, -0.0702] |
| w5_minus_w1 | -0.0226 [-0.0347, -0.0117] | -0.0120 [-0.0361, +0.0110] | -0.0311 [-0.1256, +0.0701] |
| w10_minus_w1 | +0.0998 [+0.0847, +0.1155] | +0.1351 [+0.1020, +0.1670] | +0.1710 [+0.0361, +0.3173] |

Main effects average over the other toggle. Interaction equals a1r1 − a1r0 − a0r1 + a0r0. A negative change favors treatment. The [paired intervals](objectives.json) use 10,000 document draws stratified by domain. They describe variation within this development panel at a single training seed.

## Independent causal scores

The same 256-token suffix is scored one token at a time after each prefix. The separate linked panel contains 512 questions across 32 other documents. Its 1,999 answer tokens are weighted by token count. The forced run gives the reader the required pages.

| Recipe | 4K text | 16K text | Linked live | Linked forced | Complete page hits | Live exact | Forced exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| a0r0 | 7.4680 | 7.4653 | 7.2803 | 7.2936 | 1 | 0 | 0 |
| a0r1 | 7.4661 | 7.4665 | 7.2892 | 7.2746 | 0 | 0 | 0 |
| a1r0 | 7.6099 | 7.6126 | 7.2369 | 7.2167 | 0 | 0 | 0 |
| a1r1 | 7.4718 | 7.4823 | 6.9382 | 6.9440 | 0 | 0 | 0 |
| a1r1-w5 | 7.4521 | 7.4595 | 6.8762 | 6.8785 | 0 | 0 | 0 |
| a1r1-w10 | 7.5734 | 7.5820 | 6.9176 | 6.9263 | 0 | 0 | 0 |

The selected 5% recipe changes live answer NLL by -0.4040 nats per token relative to a0r0 (paired 95% interval [-0.4735, -0.3242]). For these intervals we resample four documents within each language and task, keeping the 16 questions per document together. The 40 single-key probes in the first table use different prompts and score just the first token for this contrast. The lower loss on the larger panel did not produce a single exact answer, even with forced evidence.

See the [serial replay and all paired contrasts](score-objectives.json).

## H100 measurements

| Recipe | Positions/s | GPU busy | GiB/card | Board use | Whole-job busy | H100-hours |
|---|---:|---:|---:|---:|---:|---:|
| a0r0 | 417,549 | 98.47% | 73.81 | 92.67% | 91.57% | 1.716 |
| a0r1 | 417,414 | 98.47% | 73.81 | 92.67% | 91.43% | 1.707 |
| a1r0 | 416,278 | 98.53% | 73.81 | 92.67% | 91.28% | 1.711 |
| a1r1 | 416,770 | 98.46% | 73.81 | 92.67% | 91.11% | 1.727 |
| a1r1-w5 | 420,121 | 99.01% | 73.81 | 92.67% | 91.31% | 1.707 |
| a1r1-w10 | 417,153 | 98.42% | 73.81 | 92.67% | 91.29% | 1.722 |

Throughput is the median across updates 21–120. GPU busy and board memory are means over per-card time samples during those updates. Whole-job utilization includes startup, saves and evaluation. The scheduler supplies billed hours. GPU activity describes time with running kernels and does not measure arithmetic efficiency.

Run [the objective analysis](../../../experiments/icml2027/campaign/README.md) and then `python -m analysis_dev.objective_table --root DIRECTORY` on those verified exports. Add `--serial DIRECTORY/score-objectives.json` after the frozen scoring job is reconciled.
