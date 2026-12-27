# LaLand-V2 H/L pilot review and next milestone

**[Milestone completed December 27, 2026](FINAL.md)** · Both arms reached step 3,815. Keep L-only as the baseline and hold scaling. The review and decision rules below preserve the pre-run assessment.

December 26, 2026 UTC · [Paired endpoint progress](ENDPOINT.md) · [Step 2,000 decision](DECISION.md) · [Follow the milestone execution](RUN.md) · [Feedback diagnostics](FEEDBACK.md) · [Design and evaluation protocol](../../HL.md) · [Pilot implementation](../../experiments/hl-nex-pilot/README.md)

**Original recommendation from the pre-run review**

Hold scaling. Extend the L-only control to step 2,000 first. That comparison reuses the best saved H/L checkpoint and costs an estimated 18.4 H100-hours of training. The only completed matched comparison with a document-level interval favors L-only. No new training or FP8 run was submitted for this review.

## What the pilot establishes

The goal is to beat Qwen3.5-35B at low serving cost with two components below 4B parameters each. L predicts tokens. H reads intermediate L states every eight positions, refines a plan twice and feeds it back through a learned gate. The 542.65M pilot uses 297.91M parameters in L and 244.74M in H and its interface. The proposed full design uses 2.02B and 3.48B respectively. The 2B pilot budget counts input positions.

The eight-H100 BF16 run stopped after 2,031 of 3,815 updates. **Step 2,000 is the last verified save** with 1,048,576,000 of 2,000,158,720 positions (52.42%). Recovery must replay the 31 unsaved updates. The fallback repeated the same tail. All ten payload checksums passed for each proposed restart point, H/L at 2,000 and L-only at 1,250. The [training ledger](../hl-nex-progress/updates.csv) counts it once.

### Development cross-entropy

Lower is better. The macro mean weights English, Chinese, math and QA equally over the same 32 development windows. Deltas below subtract full H/L from the comparison arm. Positive values favor H/L.

| Step | L-only | H/L | L-only minus H/L | Disabled feedback minus H/L |
|---:|---:|---:|---:|---:|
| 954 | 4.366825 | — | — | — |
| 1,000 | 4.314527 | 4.314753 | −0.000226 | −0.000084 |
| 1,250 | 4.066714 | 4.068223 | −0.001509 | +0.000005 |
| 1,500 | — | 3.912572 | — | −0.000024 |
| 1,750 | — | 3.770903 | — | +0.000052 |
| 2,000 | — | **3.702543** | — | +0.000018 |

The two-H100 evaluation and independent CPU evaluation each covered [all 21 retained states](../hl-nex-checkpoint-eval/scores.csv), including eight training checkpoints and 13 probe or profile states. Reaggregating private window results reproduced the published CSV byte for byte. The table uses H100 BF16. Step 1,500 comes from the [earlier paired evaluation](../hl-nex-controls/README.md) and was outside the retained set.

- **Learning.** All four domains improved between steps 954 and 2,000. Macro CE fell 15.2% over 548.4M additional positions. That training curve cannot separate the effect of H from the benefit of more data.
- **Training contribution.** At step 1,250 both arms had taken 296 updates from the same foundation. L-only scored slightly better in every domain. The macro difference was −0.001509 with a paired 95% interval of [−0.002026, −0.000892] across 165 documents. The interval covers development sampling uncertainty for seed 42. Variation across seeds remains unknown.
- **Cost.** The [matched continuation](../hl-nex-controls/bf16-1250.json) took 9.65 H100-hours for H/L and 7.46 for L-only including saves and validation. H/L cost about 29% more. Training throughput was 36,872 versus 47,374 positions/s.
- **Feedback.** Disabling H at step 2,000 changed CE by +0.0000175 in BF16 and +0.00000015 in CPU FP32. These are point estimates. The BF16 intervals at 1,250 and 1,500 include zero. Median logged gate magnitude fell from 0.01057 over steps 1,155–1,204 to 0.000081 over 1,951–2,000. A small gate alone cannot establish collapse because the projected signal can change scale. There is little evidence of a useful immediate effect on this panel.
- **Scope.** QA here measures text prediction. Zero-shot accuracy, Qwen comparisons and serving costs remain unmeasured.

## Why training stopped

Both recovery profiles failed on rank 6 at step 2,032 with a 192 MiB allocation request under a 71.25 GiB allocator cap. The original failure at 1,262 had been passed. The [pilot memory policy](../hl-nex-pilot/REVIEW.md) separately limits estimated board memory to 73 GiB.

A [read-only reconstruction](../../experiments/hl-nex-pilot/audit_shapes.py) from the frozen packing ledger found a group of 16 sequences padded to 4,096 positions on rank 6 at 2,032. It contained 63,557 real positions. Both bucket settings put all 16 together. Step 1,302 succeeded with an equally large padded group, so shape alone cannot explain the failure.

| Per-GPU windows × accumulation | Largest padded group at 2,032 | Largest across 2,001–3,815 |
|---|---:|---:|
| 16 × 1, observed layout | 65,536 | 65,536 |
| 8 × 2, proposed layout | 32,768 | 32,768 |

The [group sizes](shapes.json) describe tensor shapes. GPU memory savings still need measurement. Reproduce with the private immutable pilot ledger from the repository root.

```bash
python experiments/hl-nex-pilot/audit_shapes.py "$STORE/ledger.sqlite"
```

## Next milestone · Does H earn its cost at matched training budgets?

The following work is proposed. Use one eight-H100 node, a fixed 3,815-step schedule, BF16, seed 42 and 128 windows of 4,096 positions per update. Keep confirmation and test data sealed during development.

1. **Get the missing control.** Restore L-only at 1,250 with its optimizer, rank RNGs and cursor. Match the recovered H/L data order, masks, learning rates and 128-wide minimum bucket where possible. Qualify any configuration change in a separate verified run. Compare per-update active targets and source counts. Save and score 1,500, 1,750 and 2,000. Treat 2,000 as the primary development comparison. Re-score both arms at the document level and report domain and macro deltas with 10,000 paired, within-domain bootstrap draws. Report actual GPU-hours separately.
2. **Test a safe recovery.** The [old importer](../../experiments/hl-nex-pilot/import1250.py) pins microbatch 16. Implement and test a separate layout migration preserving the verified step-2,000 pair, all eight optimizer shards, schedule, RNGs and cursor 256,000. Check sample identities and gradient agreement on a common update before qualifying 8 × 2. Run a save/restore probe and a 120-update profile covering 2,032. Require finite updates, no skipped data, successful restart and all workers within the pilot limits. Record peak reserved and board memory separately. Preserve the original saves.
3. **Decide at 2,000.** If the lower paired 95% bound for L-only minus H/L is positive, finish both arms to 3,815 and compare quality at equal positions and equal measured GPU-hours. If the interval spans zero, use the paired 3,815 endpoint to resolve the trend before any scaling. If the upper bound is negative, prioritize a diagnostic screen over extending this H variant. Compare the direct planner with and without history against iterative H and L-only. Measure the gated feedback RMS relative to L's residual, plus zero-gate, shuffled-plan and disabled-history effects. Keep failed trials in the report.
4. **Confirm before scaling.** Select a single candidate on development data. Require a positive lower paired bound on the held-out confirmation split across seeds 42, 43 and 44 and a gain at equal compute before promoting to 10B positions. Use the [locked comparison](../../HL.md#locked-comparison) for later Qwen claims, including matched tracks, batch 1 and 8 latency, GPU-seconds per correct answer and the 1.30× L serving-time limit.

| Incremental work | Updates | Wall time on 8 H100s | H100-hours |
|---|---:|---:|---:|
| L-only 1,250 → 2,000 | 750 | 2.31 h | 18.4 |
| H/L 2,000 → 3,815 | 1,815 | 7.19 h | 57.5 |
| L-only 2,000 → 3,815 | 1,815 | 5.58 h | 44.6 |

Planning estimates use 47,374 L-only and 36,788 H/L positions/s. The latter uses steps 1,251–2,000. Queue time, qualification, evaluation, saves and retries are extra. Re-estimate after measuring 8 × 2.

### Independent FP8 experiment

The [FP8 harness](../../experiments/hl-nex-pilot/fp8/screen.py) failed during BF16 restore before its first optimizer step. Its argument object omitted `variant`, which the trainer reads when constructing the model. There is no paired speed or accuracy result. Pass the validated checkpoint variant, test the actual restore and one update per arm, then repeat the [24-update comparison](../../experiments/hl-nex-pilot/fp8/README.md) from 1,250 with four warmups and common BF16 scoring. Keep FP8 separate from the architecture decision until both arms complete.
