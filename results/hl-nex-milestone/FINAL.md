# LaLand-V2 · Nex-N3 pilot decision

December 27, 2026 UTC · [Original plan](README.md) · [Paired scores](paired3815.json) · [Checkpoint audit](audit3815.json) · [Reproduction](../../experiments/hl-nex-pilot/endpoint/resume3750/README.md)

**Keep the BF16 L-only model as the development baseline. Hold scaling of this iterative H/L design.** Both arms completed 3,815 updates and 2,000,158,720 scheduled input positions. At equal positions, the difference in validation loss was too small to resolve on the development panel. H/L used 42.0% more H100-hours after the common foundation. At the L-only budget, L-only had the lower observed loss.

![The loss curves overlap by update. L-only reaches each loss level with fewer H100-hours.](budget.svg)

## Did H improve predictions?

L has 297.91M parameters. Adding H and its interface brings the pair to 542.65M. Both arms started with the same L at step 954 and followed the same 3,815-step schedule. The [primary step-2,000 comparison](DECISION.md) gave L-only minus H/L cross-entropy (CE) of +0.000689, with a paired 95% interval of [−0.000874, +0.001584]. That interval crossed zero, so the plan called for finishing both arms. The negative-upper-bound condition for prioritizing direct planners at 2,000 did not occur.

### Matched BF16 development results at step 3,815

Lower CE is better. Positive differences favor H/L.

| Domain | L-only | H/L | L-only minus H/L | Paired 95% interval |
|---|---:|---:|---:|---:|
| English | 3.892110 | 3.892644 | −0.000534 | [−0.001329, +0.000421] |
| Chinese | 4.325394 | 4.325039 | +0.000355 | [−0.000753, +0.001276] |
| Math | 2.745675 | 2.746983 | −0.001308 | [−0.002326, −0.000534] |
| QA | 1.933181 | 1.932839 | +0.000342 | [−0.000294, +0.001502] |
| **Equal-domain mean** | **3.224090** | **3.224376** | **−0.000286** | **[−0.000731, +0.000174]** |

The 32 development windows contain 196 pieces from 165 documents and 130,876 active targets. We paired document identities and prediction masks and resampled documents within each domain 10,000 times. Training and bootstrap seeds were 42. These intervals measure development sampling uncertainty for one training seed. They cannot establish equivalence or estimate variation across training seeds. The domain results are exploratory. Math favored L-only on just 19 documents. A single QA document accounts for 53.9% of QA targets. QA CE measures prediction of the text, with no zero-shot accuracy measurement.

[Feedback measurements](FEEDBACK.md) show that the gated signal entering L fell from 0.10756% of L's midpoint RMS at 1,250 to 0.000397% at 3,815. Disabling feedback at 3,815 changed BF16 CE by −0.0000073, with interval [−0.000122, +0.000088]. Separate CPU FP32 interventions disabling feedback, shifting plan slots and removing history reads all yielded intervals spanning zero. The learned gate strongly attenuates the plan. These measurements leave open whether H influenced optimization earlier.

## What can the same compute budget buy?

| Evaluated state | Step | H100-hours since step 954 | Macro CE |
|---|---:|---:|---:|
| L-only endpoint | 3,815 | 75.16 | 3.224090 |
| Best H/L within that budget | 3,000 | 74.00 | 3.404267 |
| First H/L evaluation above budget | 3,250 | 84.00 | 3.342996 |
| H/L endpoint | 3,815 | 106.75 | 3.224376 |

L-only led by **0.180177 CE** at a common 75.16 H100-hour ceiling. The H/L evaluation used 1.16 fewer hours. Even its next evaluation, 8.84 hours over budget, trailed L-only. These are discrete validation points on the fixed schedule. We did not interpolate performance, retune the learning-rate horizon or measure both models at the exact same elapsed second.

The [cost series](paired3815.json) sums eight times the per-update wall time, including checkpoint saves and validation. It excludes the shared foundation, qualification, run startup, evaluation jobs, failed saves and duplicate work. All 2,861 updates after step 954 matched on source counts, active targets, padding, L learning rate and cumulative positions. The frozen ledger confirms 1,497,903,982 active targets in this interval.

[Scheduler accounting](allocations.csv) gives a separate **189.96 H100-hours** for the eight new allocations in this milestone. Each used eight H100s, with no overlap. This measure includes setup, qualification, retries, failed attempts and the precision experiment. It excludes queue time and work inherited from older runs. For each allocation, multiply the scheduler's run-to-finish milliseconds by eight and divide by 3,600,000. The scheduler and matched-training totals overlap and should never be added.

## Recovery and integrity

- [Memory recovery](RUN.md) preserved 128 windows per update with eight GPUs, eight windows per GPU per microbatch and two accumulation rounds. Aggregate relative gradient error was 0.383% for H/L and 0.369% for L-only. Smaller pathways had larger relative norm changes in the [H/L comparison](DECISION.md). The 120-update restart replay passed step 2,032 at 67.35 GiB estimated board use and peaked at 67.84 GiB, including 66.26 GiB reserved. Over steps 2,001–3,815 H/L peaked at 71.06 GiB estimated board use and 69.47 GiB reserved. L-only peaked at 68.85 and 67.27 GiB respectively.
- The [endpoint log](ENDPOINT.md) includes the initial H/L import failure and the two interrupted L-only saves. Bundling the comparison helper fixed the import. L-only restarted from 2,250 and 3,750. The last attempt wrote locally and verified the reserved shared copy before publication. All 249 and 64 repeated updates matched on training CE, logged gradients, source counts, active targets, padding and L learning rate. Their 8.33 extra H100-hours are excluded from the matched training series.
- [Both final checkpoints](audit3815.json) passed checks on all 20 payload hashes, both manifests and all 16 rank states. Each rank recorded cursor 488,320 and scheduler step 3,815 of 3,815. The comparison reproduced byte for byte from private document scores. Training checkpoints remain in native format. Only temporary qualification copies were compressed as differences against rank zero. All 70 reconstructed payload hashes passed. The private workspace includes extraction instructions.

## Precision and next decision

The [repaired mixed FP8 trial](RUN.md#native-mixed-fp8-trial) restored the same H/L step-1,250 state for both arms. One-update probes passed. Each arm then ran 24 updates with four warmups and common BF16 scoring. Mixed FP8 ran at 34,055 positions/s versus 35,899 for BF16, **5.14% slower**, and reduced estimated peak board use by 1.48 GiB. Final CE was 4.067017 versus 4.067697. This short trial cannot establish long-run quality. Keep BF16 for this implementation.

**Stop this variant at the pilot.** Its development interval includes zero and it missed the equal-budget criterion. Confirmation and test remain sealed. No extra seeds, 10B extension, production training or Qwen comparison were launched. If architecture work resumes, first screen direct planners with and without history against this iterative model and L-only on a fixed development budget. Require a credible quality gain and a compute gain before spending on confirmation across seeds 42, 43 and 44. The [locked protocol](../../HL.md#locked-comparison) still governs any later comparison with Qwen3.5-35B, including latency, GPU-seconds per correct answer and the 1.30× L serving-time limit.
