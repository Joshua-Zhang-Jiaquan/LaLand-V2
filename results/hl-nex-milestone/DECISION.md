# Step 2,000 decision · Finish the paired pilot, hold scaling

[Final pilot decision and cost comparison](FINAL.md) · [Verified checkpoints](audit3815.json)

December 26, 2026 · [Matched results](comparison.json) · [Training costs](decision.json) · [Feedback diagnostics](FEEDBACK.md) · [Run log](RUN.md)

The prespecified macro development CE difference was **+0.000689** with a paired 95% interval of **[−0.000874, +0.001584]**. Positive values favor H/L. The interval includes zero. Under the [milestone rule](README.md), this calls for both pilot arms to reach 3,815 if recovery qualifies. Neither scaling nor a claim of superiority is justified.

## What changed after step 1,250?

| Step | L-only | H/L | L-only minus H/L |
|---:|---:|---:|---:|
| 1,250 | 4.066714 | 4.068223 | −0.001509 |
| 1,500 | 3.912420 | 3.912572 | −0.000152 |
| 1,750 | 3.771060 | 3.770903 | +0.000157 |
| 2,000 | 3.703232 | 3.702543 | +0.000689 |

The lead changed sides. Step 2,000 was selected before the L-only extension. Step 1,500 and 1,750 are descriptive checkpoints. All 750 updates matched on source counts, active targets, L learning rates, positions and padding. Both arms used the same step-954 L foundation, seed 42, BF16, data order, global batch, masks, tokenizer and optimizer horizon. The H/L continuation used a 40 GiB activation budget and L-only used 32 GiB.

| Domain at 2,000 | L-only | H/L | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| English | 4.351880 | 4.350473 | +0.001407 | [+0.000747, +0.002142] |
| Chinese | 4.933542 | 4.931485 | +0.002057 | [+0.001336, +0.002712] |
| Math | 3.194149 | 3.192486 | +0.001663 | [+0.000450, +0.003202] |
| QA | 2.333358 | 2.335727 | −0.002370 | [−0.008577, +0.000359] |

The QA estimate favors L-only and has the widest interval. Domain intervals are exploratory, without a multiple-comparison correction. The primary endpoint averages the four domains equally. We used 10,000 within-domain paired document bootstrap draws from 165 documents and 130,876 active targets. Single-seed uncertainty across training runs is unknown. QA measures text CE.

## Does the gain cover the cost?

| Budget | L-only | H/L |
|---|---:|---:|
| Positions/s, steps 1,251–2,000 | 48,104 | 36,788 |
| H100-hours, steps 1,251–2,000 | 18.44 | 24.21 |
| H100-hours, steps 955–2,000 | 25.91 | 33.86 |

H/L used **30.7% more** H100-hours after the common foundation. Costs include per-update wall time, validation and saves. They exclude the shared foundation, warmup profiles, queue and job startup, failures, repeated unsaved tails and independent evaluations.

At nearly equal training cost, L-only at 2,000 achieved **3.703232** CE in 25.91 H100-hours. The nearest saved H/L result was **3.770903** at step 1,750 in 25.79 H100-hours, 0.44% less compute. L-only leads by about 0.06767 CE in that comparison. It includes 250 extra updates and is a checkpoint comparison with a small cost mismatch. The current evidence favors L-only for a fixed compute budget.

The [decision script](../../experiments/hl-nex-pilot/milestone/decision.py) rebuilds cumulative costs from the separate training intervals. It uses the macro confidence interval to choose the next pilot action. The later serving-cost comparison needs fresh latency and accuracy measurements.

## Recovery check at step 2,001

The [one-update comparison](gradient.json) replayed 523,534 active targets in both layouts. The absolute training CE difference was 0.00001223. Aggregate relative L2 gradient error over 739 tensors was 0.383%, inside the proposed 3% tolerance. The global measurement is dominated by L. Pre-clip L norm changed from 0.482771 to 0.482789, H from 0.00005034 to 0.00004626 and the interface from 0.00009576 to 0.00011863. The latter two norm changes were approximately −8.1% and +23.9%. This passes the aggregate check but leaves scope for numerical divergence of the smaller pathways after rebatching. Both endpoint arms should use the same new layout. Follow the [separate memory replay](RUN.md) for the step-2,032 check.
