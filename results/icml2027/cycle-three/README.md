# Copy alignment on a fresh development panel

[Mechanism and controls](../../../experiments/icml2027/cycle_three/README.md) · [Previous development cycle](../cycle-two/README.md)

## Initial qualification and storage failures

The first [verified aligned flat reader](initial-profile.json) recovered 20/20 English and 20/20 Chinese answers at 120 updates, with no exact answers after evidence removal. In [greedy CPU replay](initial-interventions.json) disabling alignment, memory or copying separately eliminated all correct answers. Disabling feedback preserved all 40 answers without a single change. This demonstrates a benefit of matching repeated text inside an already retrieved page on these 40 development probes. The benefit of iterative reading remains unproven. The linked diagnostic was 210/512. Text loss still rose from 6.9394 at 4K to 6.9450 at 16K.

The fixed-query profile also finished its transfer. Two concurrent workers completed training but failed to deliver intact endpoints. Neither incomplete result is eligible. Including the initial quota failure, direct mount failure, one successful hardware probe and these three allocations, cumulative scheduler charges reached 207.8933 H100-hours. The common volume now uses a preallocated file for each worker. Four concurrent synthetic transfers of 192 MiB each passed full destination readback. A new matched release repeats the whole cohort with this transport change to keep its source identity consistent.

## Matched hardware profiles

The complete replacement cohort trained from scratch for 120 updates on the same 236 suffixes and 40 retrieval probes. All models used seed 42 and processed 62,914,560 positions during training. Every model retrieved the target page on all 40 probes. All six aligned models also recovered every answer. Removing evidence eliminated all 40 exact answers in each of those models. None of the six consistently selected the latest of conflicting entries. That harder exploratory check yielded 22 to 29 correct answers per 40. Single-read models already reached the ceiling on the main retrieval measure.

| Arm | 4K NLL | 16K NLL | First / 40 | Net EN / 20 | Net ZH / 20 | Linked / 512 | Positions/s | Trainer hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FB | 7.12575 | 7.12791 | 8 | 0 | 1 | 0 | 349,276 | 0.6061 |
| F1 | 6.93426 | 6.94003 | 40 | 20 | 20 | 205 | 351,969 | 0.6086 |
| F2 | 6.95288 | 6.95806 | 40 | 20 | 20 | 200 | 347,246 | 0.6152 |
| FF | 6.94741 | 6.95208 | 40 | 20 | 20 | 212 | 348,307 | 0.6140 |
| HB | 7.28767 | 7.28939 | 4 | 0 | 0 | 0 | 356,256 | 0.5336 |
| H1 | 7.06265 | 7.06251 | 40 | 20 | 20 | 196 | 359,718 | 0.5341 |
| H2 | 7.13277 | 7.12532 | 40 | 20 | 20 | 188 | 353,322 | 0.5416 |
| HF | 7.02727 | 7.03115 | 40 | 20 | 20 | 196 | 354,707 | 0.5438 |

F2 and H2 improved NLL by 2.38% and 2.25% against FB and HB, respectively. Both comparisons changed alignment alone. Adding a second read increased NLL by 0.26% and 0.89% relative to F1 and H1. Scientific costs in this table exclude checkpoint transport to private storage. Total scheduler charges for the eight profiles were 6.8244 H100-hours, including transfer. The full campaign had consumed 214.7178 hours before the continuations.

[Profiles and bills](arms-120.json) · [Matched differences](contrasts-120.json) · [Conflicting entries](conflicts-120.json)

Intervals use 10,000 paired resamples with equal domain or language weighting. They capture variation across development examples at a single seed. The maximum possible recall on this fixed set does not imply a population accuracy of 100%.

## Interrupted delivery at 512 updates

The first FF continuation reported trainer exit zero. Its output stream stopped after 282 complete frames of the last checkpoint. The scheduler closed it as failed after 1,580 seconds, costing 3.5111 H100-hours. The partial directory stays private and contributes no measurements. All files from the previous 120-step allocation still match their original hashes.

The [recovery controller](../../../scripts/icml2027-cycle-three-recovery.py) permits a single repeat of the identical screen from this verified boundary. It requires the terminal failure, unchanged input inventory and a new reviewed ticket and receipt. The default launcher still rejects failed predecessors. The repeat must complete all original checks before its results are eligible. Both allocations count toward the scheduler bill.

The [additional text diagnostic](../../../scripts/icml2027-cycle-three-context.py) replays the 236 development suffixes on CPU. It shuffles only the first 12,288 tokens in 128-token groups. Feedback and alignment interventions reuse the same committed prefix and change only suffix prediction. Disabling the pointer scores the same hidden states without the copy distribution. The constructed retrieval trials supply the separate evidence removal control. Natural text has no span annotations for that intervention.

## Eight screens at 512 updates

The FF repeat passed the original transfer checks and the accounting review. The eight configurations each saw 268,435,456 training positions at seed 42. The 4K and 16K columns score identical suffixes within each model. Linked results are a separate, overlapping diagnostic. The throughput column is the initial hardware profile. Trainer hours include development scoring. Scheduler hours include startup, checkpoint delivery, and failed attempts.

| Arm | 4K NLL | 16K NLL | First / 40 | Net EN / 20 | Net ZH / 20 | Linked / 512 | Positions/s | Trainer hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FB | 6.47509 | 6.51189 | 16 | 4 | 5 | 221 | 349,276 | 2.4473 |
| F1 | 6.38442 | 6.38939 | 40 | 20 | 20 | 216 | 351,969 | 2.4546 |
| F2 | 6.44125 | 6.44325 | 40 | 20 | 20 | 219 | 347,246 | 2.4642 |
| FF | 6.38046 | 6.38790 | 40 | 20 | 20 | 218 | 348,307 | 2.4601 |
| HB | 7.04881 | 7.06182 | 9 | 3 | 6 | 220 | 356,256 | 2.1612 |
| H1 | 6.79377 | 6.80171 | 40 | 20 | 20 | 218 | 359,718 | 2.1587 |
| H2 | 6.89568 | 6.90403 | 40 | 20 | 20 | 209 | 353,322 | 2.1861 |
| HF | 6.90836 | 6.91478 | 40 | 20 | 20 | 211 | 354,707 | 2.1881 |

**Alignment worked on repeated spans.** At equal positions with trainer costs within 2%, F2 improved loss over FB by 1.054% (paired 95% interval 0.646% to 1.498%). H2 improved over HB by 2.234% (1.848% to 2.666%). Each gained 31 net answers on 40 probes. The latest-entry check was harder. Aligned models resolved 28 to 31 conflicting entries per 40. The unaligned pair got 2 and 6. No model lowered NLL with 16K relative to 4K.

**A second evolving read did not improve either single reader.** F2 increased loss by 0.843% versus F1. H2 increased loss by 1.504% versus H1. All four already recovered every primary answer. The fixed-query FF had the lowest loss by 0.00149 nats over F1. Direct fixed-versus-evolving contrasts point in opposite directions across the two architectures. H/L models used fewer trainer hours at 512 steps, so across-architecture comparisons at equal positions are descriptive.

The two-hour saves all exceeded the specified 2% overshoot. They cannot establish matched-cost success even when the two models have similar bills. The charge for this cohort through step 512 was 27.2956 H100-hours, including the failed FF delivery. The campaign total was 235.1889 before the extensions.

**Extension decision.** Continue F1, F2, H1 and H2 from the verified boundaries to 2,048 updates. This preserves one- versus two-read comparisons within both architectures and isolation of H/L at each depth. The four-arm limit excludes fixed-query and unaligned extensions. Repeat the cost, context and causal checks before any promotion decision. No confirmation or external cases were used.

[Verified screens](arms-512.json) · [Paired intervals](contrasts-512.json) · [Two-hour saves](hour-2-512.json) · [Conflicting entries](conflicts-512.json)

On the [shared 16-document CPU comparison](shared-text-512.json), FF scored 2.23225 bits per byte. F1 scored 2.25601 and H1 scored 2.37155. Even FF used 3.95 times as many bits per byte as [Qwen3.5-4B](../cycle-two/qwen4b-development.json) on this small 4K development sample. Model sizes and training budgets differ. This is an early gap measurement.

## Interventions at 512 updates

On [greedy CPU replay](interventions-512.json), all four extended arms matched every development exact-match decision from their 512-step GPU evaluations. Disabling alignment, the copy distribution or memory separately eliminated all 40 correct answers in every arm. Forcing the evidence pages and disabling feedback each left all answers unchanged. The test has little power to detect further improvement because single readers are already perfect on the primary probes.

For [F2 natural text](context-F2-512.json), the following entries are the relative NLL reduction from using the intact 16K reader instead of each intervention. Each pair scores the same 256 tokens per document on CPU in BF16. Intervals come from 10,000 paired document draws across 236 development documents at one seed.

| Comparison | NLL reduction | 95% interval |
|---|---:|---:|
| 4K | −0.0316% | −0.3186% to 0.2205% |
| Shuffled distant text | −0.0055% | −0.1154% to 0.1150% |
| Disabled feedback | 0.00308% | 0.00003% to 0.00625% |
| Disabled alignment | 2.5744% | 2.1715% to 3.0361% |
| Disabled copying | 8.7650% | 7.6864% to 9.9364% |

The tiny feedback effect is far below the target size even at the upper bound. A frozen-weight intervention answers a different question from training two independent architectures. Neither test establishes that intact distant context improves natural-text prediction.

## Four extensions at 2,048 updates

**The flat single reader led on language loss.** All four 200,693,283-parameter models trained for 1,073,741,824 positions at seed 42. Both single readers already reached 40/40, so another read could not meet the required five-point gain. No arm improved causal NLL at 16K over its own 4K score. These are development results.

| Arm | 4K NLL | 16K NLL | First / 40 | Net EN / 20 | Net ZH / 20 | Linked / 512 | Positions/s | Trainer hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | 5.40598 | 5.41084 | 40 | 20 | 20 | 226 | 351,969 | 8.1698 |
| F2 | 5.47683 | 5.48329 | 40 | 20 | 20 | 219 | 347,246 | 8.2507 |
| H1 | 5.51744 | 5.52765 | 40 | 20 | 20 | 235 | 359,718 | 7.7212 |
| H2 | 5.67219 | 5.67988 | 40 | 20 | 20 | 233 | 353,322 | 7.7839 |

Throughputs are from the 20-warmup, 100-update training profiles. They do not measure serving speed. All four workers passed the two-update restart checks from both boundaries. [Hardware summaries](arms-2048.json) include cumulative scheduler charges. The extensions added 25.7933 H100-hours to the campaign.

- [Equal positions](contrasts-2048.json). At trainer costs within 1% for each pair, the second read increased NLL by 1.339% in the flat pair (95% interval 1.147% to 1.532%) and by 2.754% for H/L (2.498% to 3.002%). H1 used 5.5% fewer trainer hours than F1 but had 2.159% higher NLL. The across-architecture comparison exceeds the 2% cost tolerance.
- [Six-hour crossings](hour-6-2048.json). F2 temporarily led F1 by 1.578% at steps 1,493 and 1,511, respectively. Their costs were 6.135 and 6.137 hours, both above 6.120. Treat this reversal as exploratory. H2 and H1 passed the cost window at 6.072 and 6.069 hours. H2 had 2.204% higher NLL. No second read gained net recoveries in either pair.
- [Conflicting entries](conflicts-2048.json). F1, F2, H1 and H2 selected the latest answer on 27, 25, 30 and 31 of 40 probes. The perfect primary result does not generalize to this harder task. Removing the inserted evidence eliminated all primary exact matches.
- [Shared text](shared-text-2048.json). On 16 unsealed 4K continuations, F1 improved from 2.25601 to 1.89908 bits per byte. F2, H1 and H2 scored 1.90997, 1.93170 and 2.00372. The [primary Qwen3.5-4B reference](../cycle-two/qwen4b-development.json) scored 0.56448. F1 therefore requires 3.36 times as many bits per byte on this diagnostic.

**Decision.** Hold confirmation and scale transfer. The principal gain in this cycle came from aligning repeated spans. Neither two-read model met the joint improvement criteria. The 10,000 paired resamples measure document variation conditional on seed 42. Training-seed uncertainty remains unmeasured. No claim about 524K performance, serving efficiency, general capability or external superiority follows.

## Final intervention results

[CPU replay](interventions-2048.json) matched every GPU exact-match decision across the four trained models. The same 40 probes were reused across models. Each retained 40 correct answers with feedback disabled and 40 with forced pages. Each dropped to zero when alignment, memory or copying was separately disabled.

The table gives the intact model’s relative reduction in suffix NLL in percent compared with each condition. Negative entries favor the intervention. All comparisons use the same 236 documents with 10,000 paired draws conditional on seed 42.

| Model and update | 4K | Shuffled prefix | Feedback disabled | Alignment disabled | Copying disabled |
|---|---:|---:|---:|---:|---:|
| [F2 at 512](context-F2-512.json) | -0.0316% | -0.0055% | 0.0031% | 2.5744% | 8.7650% |
| [H2 at 512](context-H2-512.json) | -0.1219% | -0.0003% | -0.0009% | 2.6333% | 8.7654% |
| [F2 at 2048](context-F2-2048.json) | -0.1164% | 0.0198% | -0.0018% | 2.1774% | 7.1987% |
| [H2 at 2048](context-H2-2048.json) | -0.1366% | -0.0229% | -0.0031% | 2.0215% | 8.1819% |

At 2,048 steps, the paired 95% intervals for the benefit of feedback were −0.0054% to 0.0017% for F2 and −0.0064% to 0.0003% for H2. For both readers, the intervals for comparing intact context with short and shuffled inputs also include zero. Only the alignment and copying interventions show a substantial loss increase. These observations apply to frozen checkpoints. They leave the original decision to hold promotion unchanged.
