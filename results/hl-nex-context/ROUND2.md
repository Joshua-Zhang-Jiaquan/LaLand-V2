# LaLand-V2 round 2 · eight-H100 submission

[**Next stage · 524,288-token context**](PLAN-512K.md) · Development diagnostics, linked training and promotion rules.

December 28, 2026 UTC · [Experiment plan](PLAN.md) · [Code and reproducibility](../../experiments/hl-nex-pilot/round2/README.md) · [Earlier 16K results](README.md)

## 23:05 UTC update

**B and C are effectively tied on 4K development loss.** B, the direct planner without archive reads, has the lowest completed CE by 0.000049 over C. B is slightly better on English, Chinese and QA. C is slightly better on math. Neither model has demonstrated an advantage in distant recall yet.

A, B and C finished 296 matched updates each and passed checkpoint verification. D passed its restore probe and 120-step profile and reached step 1,121. Its last saved training checkpoint is step 1,000. D's partial cost excludes qualification, as do the completed costs. The [step-955 migration check](gradient955.json) measured 1.27% relative gradient error.

| Arm | Counted updates | CE at 1,000 | CE at 1,250 | Training H100-hours | Peak estimated board use |
|---|---:|---:|---:|---:|---:|
| [A · L-only](round2-A.json) | 296/296 | 4.314506 | 4.069244 | 20.76 | 35.18 GiB |
| [B · Direct without archive](round2-B.json) | 296/296 | 4.314640 | 4.066725 | 26.08 | 39.23 GiB |
| [C · Direct with archive](round2-C.json) | 296/296 | 4.314562 | 4.066773 | 25.85 | 39.27 GiB |
| D · Iterative with archive | 167/296 | 4.314665 | — | 15.45 | 39.31 GiB |

### Matched 4K development loss at step 1,250

| Domain | A | B | C | B minus C |
|---|---:|---:|---:|---:|
| English | 4.716280 | 4.713322 | 4.713746 | -0.000424 |
| Chinese | 5.459981 | 5.458080 | 5.458545 | -0.000465 |
| Math | 3.515094 | 3.512619 | 3.511679 | +0.000940 |
| QA | 2.585622 | 2.582878 | 2.583124 | -0.000246 |
| Macro | 4.069244 | 4.066725 | 4.066773 | -0.000049 |

The [1,055 training rows](round2-updates.csv) match A on source counts, active targets, padding, step, positions and L learning rate through each arm's reported step. Each completed arm covered 155,189,248 new input positions and 154,970,536 active targets. Cost includes validation and saves, excluding the foundation, startup, probes and profiles.

B improved on A by 0.062% with 25.6% more H100-hours. C improved by 0.061% with 24.5% more H100-hours. These are single-seed point estimates with no paired document intervals. The 4K results alone do not establish an archive benefit. The 524,288-position evaluation is waiting for D and quota checks. It has no scheduler receipt yet.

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

**The 16K store passed the [extension audit](audit16-AC.json) for A and C and the [same checks for B](audit16-B.json).** D, review of the frozen distance diagnostics and GPU qualification are pending. See the [supervision analysis](PLAN-512K.md#16k-training-readiness-and-a-supervision-risk) before interpreting a null result. Confirmation and test remain sealed.
