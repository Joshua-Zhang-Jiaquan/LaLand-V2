# Next training round

**December 30 at 06:18 UTC.** [S11](screens/s11-gated-s42.json) brings the total to 27 verified screens. The combined gate recovered some of the loss from forgetting alone. Its text score did not clearly separate it from writing alone. S12 and S35 are running, S13 is queued, and S15 then S16 are next. The [continuation checks](../../experiments/icml2027/phase_c_intake/README.md) passed their CPU rehearsal. No shortlist has been approved.

**December 30 at 06:08 UTC.** [S10](screens/s10-write-s42.json) is the 26th verified endpoint. It improved 16K text loss over S08 without adding an exact linked answer. S11 and S35 were running. S12 was queued. S13 and S15 are next as slots open. All 20 available post-objective profiles qualify for consideration. Keep all four finalist slots open until the remaining 12 results are resolved.

**December 30 at 06:02 UTC.** [S34](screens/s34-dense-s42.json) became the 25th verified screen. It scored 6.6297 on 16K text and recovered zero linked answers. The [S24 diagnostic](screens/STATE.md#does-aligning-the-sampling-seed-help-the-persistent-latent-model) finished. S10 and S11 were training and S35 was queued. S12 and S13 are next in the admission order. The schedule below remains the original full-round estimate.

**December 30 at 05:10 UTC.** Scheduler access returned and [S33](screens/s33-untied-s42.json) completed successfully. That brings the count to [24 verified endpoints out of 38](LATEST.md). The S10 write gate, S34 dense control and S24 seed evaluation were each queued at priority 4 for eight H100s. Another project in the shared group held eight, filling the 32-card commitment limit. S11 is next when an eight-card slot opens. See the [dated log](STATUS.md) for subsequent receipts.

**Original decision on December 30 at 04:48 UTC.** Complete the 200M comparison at 16,384 positions. Select up to four continuations only after every screen has a verified result or an independently reviewed exception. Keep development diagnostics separate from selection. The scheduler session was unavailable at the time of that planning snapshot.

[Full research plan](../../PLAN.md) · [Current results](LATEST.md) · [Frozen recipes](objective/components.json) · [Offline work split](qualification/remaining-dec30.json) · [Scheduler checks](../../experiments/icml2027/dispatch_guard/README.md)

## What to run

At 04:48 there were 23 verified results and a local step-512 endpoint for S33. Its reconciliation leaves the workload below unchanged. The other 14 models below have 199.64M to 200.02M parameters. Each uses seed 42, 512 updates and 32 rows per global update. That is 268,435,456 training positions per arm and **3,758,096,384** across the round.

| Screens | Comparison | What the result would tell us |
|---|---|---|
| S10, S11 | Write gate and combined forget/write gates | Do learned memory weights improve on additive and forget-only memory? |
| S12, S13 | Unadjusted additive and gated memory | Does length correction help under either weighting? |
| S15, S16 | Recent historical pages and no historical search | What is the incremental value of distant lexical or exhaustive reads? |
| S18, S19, S20 | Direct subtraction, no correction and an evicted-only background | How much do overlap treatment, numerical precision and duplicate mass matter? |
| S34–S38 | Dense, windowed, linear, sparse and hybrid single-pass controls | How does the proposed design compare with conventional causal baselines? |

The original normalized loss uses answer weight 0.05 and router weight 0.05 where evidence supervision is enabled. The [S24 seed diagnostic](../../experiments/icml2027/seed_dev/README.md) is one additional evaluation of a frozen checkpoint. It measures sampling sensitivity and contributes no training positions. The local preflight rechecked 114 training files, 234 evaluation files, all 14 specifications, the S24 payload and both evaluation inputs.

## How the 32-card limit applies

Use priority 4 and one eight-H100 node per admitted job. Count existing reservations across the shared group, including queued, starting and restarting work. Check again under the single writer lease before each submission. Block ambiguous attempts until reconciled. The table assumes the same number of slots remains available and each job consumes its configured time limit once. Queue delays, gaps between jobs, retries, S33 reconciliation and follow-up experiments are excluded.

| Continuously available H100s | Workers | Time at configured limits |
|---:|---:|---:|
| 8 | 1 | 20 h 30 min |
| 16 | 2 | 10 h 15 min |
| 24 | 3 | 7 h |
| 32 | 4 | 5 h 15 min |

The [allocation calculation](../../experiments/icml2027/calendar_review/remaining.py) divides the time limits as evenly as possible. With four slots, start the S24 check, S10, S11 and S34. At full limits the 14 screens consume 152 H100-hours and the evaluation 12. Record actual scheduler usage separately. These scenarios provide no queue forecast.

## Which controls face a fixed limit?

[The 16K region calculation](../../experiments/icml2027/region_bound/README.md) finds that S15, S16 and S20 cannot retrieve an evidence region in the original single-key panel, even with perfect ranking. The earliest available region is newer than every target. All three still measure the cost and predictive value of their memory choices. Keep them in the screen and record the constraint before any longer commitment. The [S16 reporting adapter](../../experiments/icml2027/nomination/README.md#reporting-a-linear-only-reader) distinguishes absent subtraction from missing instrumentation in a subtracting model.

## How to make the next decision

1. Verify source, matched exposure, numerical safety, checkpoint restart and synchronized profiles. Report both board memory and compute utilization, together with throughput and billed time. Keep the original screen recipes fixed. No supplementary CPU experiment changes them.
2. In each of the single-pass and repeated-state classes, take the lowest eligible causal loss and then the best remaining net single-key result under the [published tiebreaks](../../experiments/icml2027/nomination/README.md). Preserve the optimizer and continue each finalist from step 512 to 2,048. Rank the models again at equal cost, and report equal-position results alongside.
3. S30 currently has the lowest 16K loss at 6.6271. Its 16K loss exceeded the matched 4K result by 0.0354 and net English recovery was zero. S22 leads the linked panel with 245 of 512. S27 and S28 lead net single-key recovery with 11 of 40. These are different questions. No winner is locked.
4. Only after the pair is locked, compare three fresh 200M pairs at seeds 42–44. Each run has 10B positions across 16K, 65K, 131K, 262K and 524K. Require every [advancement gate](../../LONG_GOAL.md#advancement-and-claim-rules), including evidence farther than 262,144 positions for the long-range claim. Keep confirmation cases sealed until their approved use. The separate 524K diagnostic remains stopped.
5. The seed-45 transfer at about 1B parameters requires positive 200M evidence and separate rate, restart and [storage checks](qualification/storage-dec30.json). The hierarchy and token diffusion remain removable. The loop must justify its measured cost.

Recompute the planning table from the repository root without access to a scheduler.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -B -S -m calendar_review.remaining | cmp - results/icml2027/qualification/remaining-dec30.json
python -B -S -m unittest discover -s "$PYTHONPATH/calendar_review/tests" -q
```
