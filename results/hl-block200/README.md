# H/L 200M pilot preparation

**2026-12-29 00:37 UTC** · [Model, schedule and decisions](../../experiments/hl-block200/README.md) · [Release inventory](inventory.json) · [Audit](audit.py)

The data builder and local submission controller are active. The [4K control comparison](../hl-nex-context/ROUND2.md) completed successfully. All ten D endpoint payloads passed a second hash check. The controller is waiting locally for quota. Two other queued jobs account for all 16 shared H100 slots. There is no new scheduler receipt, trained checkpoint, GPU memory reading or model-quality result yet. No confirmation or test scoring took place.

## Verified evidence

- The frozen source passed 13 CPU tests, including future-token isolation, segmented gradient equivalence, checkpoint recovery, rejection of corrupted checkpoints, quota logic and selection rules. A separate two-rank Gloo check matched serial gradients with uneven target counts.
- On the reduced model with synthetic tokens, both 16,384-position CPU BF16 training steps completed with finite gradients. The final denoiser layer assigned 97.14% of attention weight to summarized history under A and 51.90% under B before the update. This shows a difference in weighting. There is no evidence yet of better answers or lower language loss.
- 36 releases passed byte verification, ID checks, batch composition and label accounting for **2,415,919,104 input positions** including the shared screen. The 67,108,864-position screen has 64,240 supervised answer tokens. Preparation continues toward the 10B ceiling. The ledger counts each release once.
- Development preparation verified four matched conditions per query at all five widths. The evaluator groups shuffled streams by recorded English or Chinese label. The 40 constructed 524K queries have evidence gaps of 275,660 to 511,180 positions. This verifies placement only. The earlier standalone 524K diagnostic remains held.

## Next observed outputs

The controller requests one node with eight H100s at priority 4 when eligible. Each arm must save and restore at update 2. Development language scores begin at update 32. Update 128 adds retrieval and generation controls, after which the paired selection rule chooses a continuation. If either language fails a stage gate, record the failure and hold the next stage. Keep the losing checkpoint and the winning optimizer state for review.
