# Cycle four through step 10,880

All four readers use seed 42. Each uses eight H100s. F is the flat reader. H separates the higher and lower states. The second read applies a residual correction. Every score below is a development or diagnostic result.

Each reader completed **6,776,677,376 training positions**.
The saved optimizer trajectory totals **377.61 H100-hours** across all four readers. The overlapping trainer clock totals 406.20 H100-hours. It also includes recorded work outside optimizer updates.

At [recovery admission](../restart_audit/README.md), **132.2453 of 500 optimizer H100-hours** were verified from completed allocations. At step 9,728, 98.5611 additional saved optimizer hours came from the interrupted jobs. They are excluded from that admission credit. Another 12.7616 hours across 401 unsaved updates were discarded. The admission figure is a historical snapshot. Live job charges and reservations are accounted for separately.

## Language quality and the cost of the second read

Each [development score](../window_gain/evidence/ordinary-10880.json) uses the same final 256 targets per document across two window sizes. The training window is 65,536. Ordinary development is capped at 16,384. Lower NLL is better.

| Reader | 16K NLL | 4K minus 16K NLL [95%] | 65K positions/s | Busy | GiB/card |
|---|---:|---:|---:|---:|---:|
| F1 | 3.80474 | +0.00103 [−0.00745, +0.01118] | 75,063 | 49.34% | 8.08 |
| F2 | 3.78725 | +0.00196 [−0.00651, +0.01220] | 74,594 | 48.78% | 8.12 |
| H1 | 3.94575 | −0.00663 [−0.01527, +0.00378] | 72,593 | 47.87% | 8.16 |
| H2 | 4.03408 | −0.00502 [−0.01403, +0.00584] | 70,284 | 45.92% | 8.20 |

The [last 128 updates](../efficiency_v4/steady-10880.json) give synchronized training throughput per eight-card job. Busy time uses periodic samples within eligible updates. It cannot measure useful tensor throughput. Across the [cumulative training history](../efficiency_v4/through-10880.json), extra update time was +0.99% for F2 versus F1 and +1.83% for H2 versus H1. These are single runs. Inference cost requires a separate measurement.

### Change within the 65K training stage

The F2 edge is F1 minus F2 on identical 16K targets. The context interaction is the improvement from 4K to 16K on F2 minus that on F1. Both are measured in nats per target. Positive values favor F2. A reader can predict better at both widths without gaining more from extra history.

| Update | F2 NLL | F2 edge [95%] | Context interaction [95%] | Saved optimizer H100-h |
|---:|---:|---:|---:|---:|
| [9,088](../window_gain/evidence/ordinary-9088.json) | 3.93023 | +0.02075 [+0.01339, +0.02798] | +0.00025 [−0.00164, +0.00215] | 149.28 |
| [9,216](../window_gain/evidence/ordinary-9216.json) | 3.91259 | +0.02029 [+0.01262, +0.02766] | +0.00006 [−0.00178, +0.00188] | 165.58 |
| [9,344](../window_gain/evidence/ordinary-9344.json) | 3.90508 | +0.01944 [+0.01112, +0.02836] | +0.00046 [−0.00143, +0.00237] | 181.86 |
| [9,472](../window_gain/evidence/ordinary-9472.json) | 3.89428 | +0.02001 [+0.01271, +0.02725] | +0.00118 [−0.00068, +0.00301] | 198.16 |
| [9,600](../window_gain/evidence/ordinary-9600.json) | 3.86820 | +0.01285 [+0.00512, +0.02030] | +0.00055 [−0.00120, +0.00232] | 214.48 |
| [9,728](../window_gain/evidence/ordinary-9728.json) | 3.85942 | +0.01355 [+0.00621, +0.02110] | +0.00012 [−0.00190, +0.00206] | 230.81 |
| [9,856](../window_gain/evidence/ordinary-9856.json) | 3.85256 | +0.01610 [+0.00729, +0.02517] | +0.00048 [−0.00154, +0.00254] | 247.10 |
| [9,984](../window_gain/evidence/ordinary-9984.json) | 3.85339 | +0.01581 [+0.00723, +0.02431] | +0.00118 [−0.00084, +0.00327] | 263.39 |
| [10,112](../window_gain/evidence/ordinary-10112.json) | 3.85972 | +0.01914 [+0.01044, +0.02803] | +0.00152 [−0.00033, +0.00337] | 279.70 |
| [10,240](../window_gain/evidence/ordinary-10240.json) | 3.81143 | +0.01309 [+0.00584, +0.02036] | +0.00043 [−0.00134, +0.00227] | 296.00 |
| [10,368](../window_gain/evidence/ordinary-10368.json) | 3.80188 | +0.01718 [+0.01025, +0.02418] | +0.00134 [−0.00038, +0.00304] | 312.31 |
| [10,496](../window_gain/evidence/ordinary-10496.json) | 3.82273 | +0.01718 [+0.00962, +0.02453] | +0.00167 [−0.00003, +0.00342] | 328.62 |
| [10,624](../window_gain/evidence/ordinary-10624.json) | 3.78874 | +0.01554 [+0.00792, +0.02299] | +0.00107 [−0.00057, +0.00274] | 344.94 |
| [10,752](../window_gain/evidence/ordinary-10752.json) | 3.80078 | +0.01811 [+0.01070, +0.02533] | +0.00133 [−0.00041, +0.00305] | 361.28 |
| [10,880](../window_gain/evidence/ordinary-10880.json) | 3.78725 | +0.01749 [+0.01054, +0.02453] | +0.00093 [−0.00075, +0.00260] | 377.61 |

## Distant history at step 8,954

The [full-width development check](../window_gain/evidence/windows-8954.json) uses 40 packed English and Chinese backgrounds, 10,240 targets. The [membership audit](../member_tail/README.md) found no 65K source member in this panel. The 4K and 65K readers score the same suffix.

| Reader on GPU | 4K NLL | 65K NLL | 4K minus 65K [95%] |
|---|---:|---:|---:|
| F1 | 4.95315 | 4.98525 | −0.03211 [−0.04743, −0.01924] |
| F2 | 4.90937 | 4.93926 | −0.02989 [−0.04603, −0.01612] |
| H1 | 5.18258 | 5.24273 | −0.06015 [−0.07976, −0.04238] |
| H2 | 5.24634 | 5.29474 | −0.04839 [−0.06610, −0.03279] |

### Which part of the remote read helps?

In the CPU BF16 [paired swap](../donor_65/README.md), each partner provides the other’s first 61,440 tokens. The last 4,096 tokens stay fixed. The [cue rule](../cued_65/README.md) can substitute locally selected addresses without shortening the writer’s history. All differences below use the same reader within each row. Positive values favor the second condition.

| F2 CPU comparison | Nats per target [95%] |
|---|---:|
| 4K crop minus native 65K | −0.02958 [−0.04499, −0.01573] |
| Swapped minus own prefix, native | +0.00000 [−0.00905, +0.00841] |
| Native minus cued, 65K | +0.02819 [+0.01526, +0.04262] |
| 4K crop minus cued 65K | −0.00138 [−0.00605, +0.00212] |
| Swapped minus own prefix, cued | +0.00324 [−0.00004, +0.00792] |

On the smaller [24 continuous 16K excerpts](../member_tail/README.md), 4K minus native 16K was −0.02045 [−0.04580, −0.00324]. 4K minus cued 16K was +0.00237 [−0.00728, +0.01439]. These excerpts come from 13 packed rows and are mostly Chinese.

## Local feedback and the external reference

An [earlier CPU comparison](../copy_state/TRANSFER.md) at step 2,048 used 236 documents with teacher forcing. The scalar copy state resets every 32 predictions. The fitted state and coefficients stayed fixed on development. Positive differences favor the recurrent variant.

| Recurrent copy correction | Nats per target [95%] |
|---|---:|
| Original minus recurrent, 16K | +0.00652 [+0.00511, +0.00808] |
| Static calibration minus recurrent, 16K | +0.00495 [+0.00385, +0.00622] |
| Static calibration minus recurrent, 4K | +0.00502 [+0.00399, +0.00617] |
| Extra gain over static when going from 4K to 16K | −0.00007 [−0.00055, +0.00042] |

The [step 8,834 readout](../stable_transfer/README.md) used the same 236 documents and a training-side fit for the later checkpoint. Its 16K improvement over static calibration was +0.00060 [+0.00034, +0.00091] and the extra gain over 4K was +0.00018 [+0.00002, +0.00038]. Both effects are small. This is a local recurrent state with no persistent memory across blocks.

The [same-text reference panel](../shared_text/paired-8834.json) has only 16 texts and 15,312 target bytes. Both models received a 3,840-token prefix. F2 at step 8,834 scored 1.39318 bits per byte versus 0.56448 for Qwen3.5-4B. The paired F2 deficit was +0.82870 [+0.69651, +1.01801] bits per byte. This panel uses different targets from the training dashboards.

At [step 9,728](../shared_interruption/README.md), the same F2 panel scored **1.35583** bits per byte. Its change was −0.03735 [−0.07363, −0.00755] and its remaining deficit was +0.79135 [+0.67485, +0.95970] bits per byte. This fixed panel is too small for a general benchmark claim. [Four-domain figure](../shared_figure/shared-9728.svg)

## Interpretation limits

Intervals use the resampling unit in each linked study. They describe variability over documents or paired backgrounds on reused panels. They exclude variability over training seeds and are unadjusted for examining many steps and treatments. The dense reference is a quality target with a different training history. There is no inference-cost comparison against it here.

## Source integrity

This page can be rebuilt with standard-library Python using `python -BS cycle_four_findings/render.py --through 10880` from `experiments/icml2027`. The companion [manifest](sources.json) binds all aggregate inputs. Private document scores stay off the branch.
