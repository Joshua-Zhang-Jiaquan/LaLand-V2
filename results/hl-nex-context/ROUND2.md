# LaLand-V2 round 2 · eight-H100 submission

December 28, 2026 UTC · [Experiment plan](PLAN.md) · [Code and reproducibility](../../experiments/hl-nex-pilot/round2/README.md) · [Earlier 16K results](README.md)

**Submitted at 02:02 UTC.** The scheduler accepted one priority-4 request for eight H100 SXM 80GB GPUs on one node. The initial scheduler response was queued. No GPU measurements are claimed in this submission record.

## Prepared before submission

- The new Nex-N3 development panel contains 256 separate documents from 256 previously unused shards, with 64 each in English, Chinese, math and QA. Each contains 16,896 stored tokens. Confirmation and test remain sealed.
- The panel payload SHA-256 is `214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2`. The seed is 3815. The launcher checks the frozen release before evaluation.
- CPU checks covered all 80 combinations of document and length for bilingual retrieval. One Chinese document lacked a unique key. The next eligible document replaced it for retrieval only. Both model paths passed a small CPU scoring and generation check.
- The imported step-954 foundation passed all ten payload checks. The four configuration forks passed local checks. The migration gradient check, save and restore probes, and 120-step profiles require the GPU job.

## Scheduled work

1. Evaluate frozen L-only and H/L checkpoints at 512, 4,096 and 16,384 tokens. Measure archive-off loss, page selection, exact recovery, removal, latest-value edits and unrelated-key controls.
2. Qualify the common 4K execution path, starting with L-only (A) and the direct planner with archive (C). Failures stop the job for review.
3. Run A, C, direct planning without archive (B) and iterative H/L (D) in sequence. Each arm trains from step 954 to 1,250 at 524,288 positions per update. The combined 4K training budget is 620,756,992 positions, excluding qualification and evaluation.

**The separate 16K training extension is pending.** It requires an independent linked training store, exclusions for the new development panel, matched exposure checks and review of the first stage. This allocation does not start a 10B run or open confirmation or test.
