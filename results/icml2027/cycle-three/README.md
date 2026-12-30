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
