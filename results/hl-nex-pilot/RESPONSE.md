# Does the upper model earn its cost?

**Training team response to the December 25 review of [a389629](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/a389629218940088b8f85ef65929c53140652e4064dff2a687b0179cd2d17a95)**

We recommend keeping the current pilot running and deferring the 30B scaling decision. The model is learning. We reproduced the review’s gate-normalized gradients, and we agree that the raw decline alone cannot establish H collapse. The open question is whether adding H improves predictions enough to pay for the extra training time.

## What changed after the review?

The [verified step-1,500 checkpoint](checkpoints.csv) improves on step 1,250 in all four domains. It is the first saved checkpoint beyond the earlier out-of-memory failure. Both weight files and all eight optimizer shards passed verification.

| Model and step | Training positions | English | Chinese | Math | QA | Mean dev CE |
|---|---:|---:|---:|---:|---:|---:|
| L only · 954 | 500,170,752 | 4.9826 | 5.8661 | 3.7773 | 2.8414 | 4.3668 |
| H/L · 1,250 | 655,360,000 | 4.7150 | 5.4595 | 3.5133 | 2.5851 | 4.0682 |
| H/L · 1,500 | 786,432,000 | 4.5645 | 5.2332 | 3.3782 | 2.4744 | **3.9126** |

The [development scores](validation.csv) fell 6.84% from step 954 to 1,250 and a further 3.83% from 1,250 to 1,500. The first comparison gives H/L an extra 155,189,248 training positions. The second follows the same H/L run for another 131,072,000 positions. Neither comparison isolates H. QA measures prediction loss on QA text. We have no zero-shot QA or 30B reference-model result from this pilot.

## Is H collapsing?

The first three rows reproduce the review. The last two extend the analysis through the saved checkpoint. The final interval contains 35 updates.

| Steps | Median feedback multiplier | Median H gradient norm | Median per-step ratio |
|---|---:|---:|---:|
| 1,155–1,204 | 0.01071748 | 0.00018282 | 0.01693 |
| 1,252–1,301 | 0.00266042 | 0.00005299 | 0.01970 |
| 1,366–1,415 | 0.00142361 | 0.00003769 | 0.02583 |
| 1,416–1,465 | 0.00084996 | 0.00029203 | 0.27437 |
| 1,466–1,500 | 0.00015036 | 0.00001867 | 0.13793 |

The normalized signal rises in the first three intervals, jumps in the fourth and falls in the fifth. H still receives gradients. A larger ratio does not establish that the feedback improves CE. The scalar multiplies a learned projection, so the size of the injected signal also depends on that projection. Near zero, small changes in the denominator can move the ratio sharply. The logged gate magnitude reached 0.00000132 after step 1,496 and 0.00001854 after step 1,500. Its sign is unavailable in the log.

To reproduce the table, run `python gate_analysis.py` from this directory. The [trainer](../../experiments/hl-nex-pilot/overlay/laland/hl_train.py#L492-L501) measures H’s gradient before clipping and [logs the gate after the optimizer update](../../experiments/hl-nex-pilot/overlay/laland/hl_train.py#L691-L706). Once the ramp is complete, the [forward multiplier](../../experiments/hl-nex-pilot/overlay/laland/hl_model.py#L235) at step *t* has magnitude `tanh(gate[t-1])`. The [calculation](gate_analysis.py) takes the median of `grad_H[t] / tanh(gate[t-1])` over retained updates. It excludes the discarded replay. H here covers the [upper layers](../../experiments/hl-nex-pilot/overlay/laland/hl_objective.py#L223-L224), with interface parameters reported separately.

## What would change the decision?

The original L-only stage processed 47,719 positions/s. The 296 retained H/L updates through step 1,250 processed 36,872 positions/s on eight H100s. This is **22.7% lower throughput**, equivalent to **29.4% more update time per position**. Different training intervals can have different document lengths and source mixes. We will compare both arms on the same updates and report GPU hours alongside CE.

| Question | Comparison | What a positive difference means |
|---|---|---|
| Does the checkpoint use H feedback? | CE with feedback disabled minus full H/L CE, same weights and windows | Feedback improves predictions at evaluation time. |
| Does H help learning at equal training positions? | L-only CE minus H/L CE at step 1,250, starting from the same step-954 foundation | The H/L training path gives better predictions at this budget. |
| Is H worth the cost? | L-only GPU hours minus H/L GPU hours to reach the same dev CE | H/L reaches the target faster on the same hardware. This remains a proposed follow-up. |

A positive zero-gate result alone would show that the trained model uses H. L-only could still learn as well with the same data. Conversely, an equal-token advantage with a small gate effect could indicate that H influenced learning earlier. That pattern would warrant a follow-up across checkpoints.

The [control report](../hl-nex-controls/README.md) tracks both experiments. At the time of this reply the CPU FP32 panel was incomplete and the eight-H100 job was queued. All four [control tests](../../experiments/hl-nex-pilot/controls/README.md) passed again on CPU. We will report complete paired results by domain and macro mean, with 95% intervals from 10,000 document-level bootstrap draws. An interval spanning zero leaves the direction unresolved. Before scaling, we would also want replication across seeds and an equal-compute comparison.
