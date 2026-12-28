# LaLand-V2 round 2 · eight-H100 submission

December 28, 2026 UTC · [Experiment plan](PLAN.md) · [Code and reproducibility](../../experiments/hl-nex-pilot/round2/README.md) · [Earlier 16K results](README.md)

## 14:07 UTC update

The eight-H100 allocation started at 05:32 UTC. The expanded evaluation, [step-955 migration check](gradient955.json) and both A and C restart and 120-update profiles passed. Relative gradient error was 1.27%. The 4K training runs are in progress.

| Arm | Counted updates since 954 | Latest step | Development CE at 1,000 | Development CE at 1,250 | Peak estimated board use |
|---|---:|---:|---:|---:|---:|
| A · L-only | 296/296 | 1,250 | 4.314506 | 4.069244 | 35.18 GiB |
| C · Direct with archive | 265/296 | 1,219 | 4.314562 | Pending | 39.27 GiB |
| B · Direct without archive | 0/296 | Pending | — | — | — |
| D · Iterative with archive | 0/296 | Pending | — | — | — |

[A's checkpoint](round2-A.json) passed training verification. The [training logs](round2-updates.csv) match on source counts, active target totals, positions, padding and L learning rate over all 265 shared updates. C's 30-update training CE fell from 4.42178 to 4.17993. Use matched validation results to judge the arms.

## Frozen pilot on the expanded development panel

These results use the two earlier step-3,815 checkpoints. All 256 documents contribute the same final 256 targets at each length. We computed equal-domain means and 10,000 paired document bootstrap draws within domains, with seed 42. The intervals describe sampling uncertainty for one training seed.

| Span | L-only CE | Iterative H/L CE | L-only minus H/L, paired 95% interval |
|---|---:|---:|---:|
| 512 | 3.566392 | 3.566513 | −0.000122 [−0.000804, +0.000549] |
| 4K | 3.480733 | 3.480915 | −0.000181 [−0.000925, +0.000573] |
| 16K | 3.479384 | 3.479318 | +0.000066 [−0.000682, +0.000820] |

Going from 4K to 16K reduced CE by 0.001349 for L-only and 0.001597 for H/L. Both within-model intervals exclude zero. At 16K the comparison between models remains inconclusive. Disabling the H archive increased CE by 0.000028 [−0.000077, +0.000133].

H/L selected the requested page on 2/40 trials at 4K and 1/40 at 16K. Neither model recovered any complete four-token answer at either length. All removed-evidence, latest-value and unrelated-key exact counts were also zero. Longer context gave small prediction gains without demonstrating reliable retrieval. Confirmation and test remain sealed.

[Domain and retrieval scores](frozen-dev256.json) · [Paired intervals](paired-dev256.json) · [Reproduce from private rank files](../../experiments/hl-nex-pilot/round2/compare_dev.py)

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
