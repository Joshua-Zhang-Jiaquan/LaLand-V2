# LaLand-V2 round 2 · eight-H100 submission

[**Next stage · 524,288-token context**](PLAN-512K.md) · Development diagnostics, linked training and promotion rules.

December 28, 2026 UTC · [Experiment plan](PLAN.md) · [Code and reproducibility](../../experiments/hl-nex-pilot/round2/README.md) · [Earlier 16K results](README.md)

## 16:20 UTC update

**C finished with lower validation CE in every domain, using 24.5% more H100-hours than A.** Both arms completed the same 296 updates from step 954 and passed checkpoint verification. The [step-955 migration check](gradient955.json) measured 1.27% relative gradient error. B passed its 120-step profile at 37.63 GiB peak reserved and 39.21 GiB peak estimated board memory. Counted training reached step 972. D follows B. Profiling is excluded from training progress.

| Arm | Counted updates | CE at 1,000 | CE at 1,250 | Training H100-hours | Peak estimated board use |
|---|---:|---:|---:|---:|---:|
| [A · L-only](round2-A.json) | 296/296 | 4.314506 | 4.069244 | 20.76 | 35.18 GiB |
| [C · Direct with archive](round2-C.json) | 296/296 | 4.314562 | 4.066773 | 25.85 | 39.27 GiB |
| B · Direct without archive | 18/296 | — | — | — | — |
| D · Iterative with archive | 0/296 | — | — | — | — |

The [step-1,000 profile validation](profile1000.json) gave 4.314506 CE for A, 4.314640 for B and 4.314562 for C. The 0.000078 difference between B and C is too small to draw a conclusion about the archive. B still needs to complete its separate 296-update training run for the step-1,250 comparison.

### Matched 4K development loss at step 1,250

| Domain | A | C | A minus C |
|---|---:|---:|---:|
| English | 4.716280 | 4.713746 | +0.002534 |
| Chinese | 5.459981 | 5.458545 | +0.001436 |
| Math | 3.515094 | 3.511679 | +0.003415 |
| QA | 2.585622 | 2.583124 | +0.002498 |
| **Macro** | **4.069244** | **4.066773** | **+0.002471** |

The [592 training rows](round2-updates.csv) match across arms on source counts, active targets, padding, step, positions and L learning rate. Each arm covered 155,189,248 new input positions and 154,970,536 active targets. The cost sums update wall time on eight GPUs, including saves and validation. It excludes the foundation, startup and qualification.

C's 0.061% relative loss reduction is a single-seed point estimate. The routine 4K validation log has no paired document interval. A comparison with B is needed to isolate archive contributions. Equal-budget quality and long-context recall for these new arms remain open.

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

**The 16K store passed the [extension audit](audit16-AC.json) for A and C.** B and D, review of the frozen distance diagnostics and GPU qualification are pending. See the [supervision analysis](PLAN-512K.md#16k-training-readiness-and-a-supervision-risk) before interpreting a null result. Confirmation and test remain sealed.
