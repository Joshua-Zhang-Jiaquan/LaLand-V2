# Can a second query improve recovery?

[Design and controls](../../../experiments/icml2027/iterative/README.md) · [Historical finalist scores](../DAY-2026-12-30.md#independent-scoring-at-matched-cost) · [Development ledger](../STATUS.md)

## Cycle one decision

**Hold promotion at 512 updates.** The best loss and the best recovery came from different models. No model reached four net recoveries in each language. Disabling query feedback left the number of exact answers unchanged for each model in each language. Disabling the copy pointer or memory eliminated every exact answer. These observations cover 13 treatments on the same 40 development prompts at one seed. They cannot establish a feedback advantage or estimate run-to-run uncertainty.

[Round A comparison](#round-a-at-512-updates) · [Replication check](#how-well-did-a0-reproduce-s30) · [Hardware and archive measurements](#hardware-qualification-at-120-updates)

## Round B repairs at 512 updates

Each run changed one part of A4, starting from scratch. All four retrieved the correct page in all 40 cases. The 256-token local causal mixer gave the lowest 16K loss. Its 0.43% gain over A4 improved 155 of 256 suffixes but added zero net answers. At update 120 it had a small overall advantage at 16K over 4K. That advantage disappeared at 512. Separate gates reduced the gap between the two context lengths while worsening both absolute losses. The span bias added one net answer at a cost of 1.11% higher NLL.

| Change from A4 | 4K NLL | 16K NLL | 16K minus 4K | Linked / 512 | Net EN / 20 | Net ZH / 20 | Trainer hours | Scheduler hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 6.54639 | 6.57657 | +0.03017 | 215 | 1 | 5 | 2.4473 | 2.5733 |
| Slot attention | 6.57828 | 6.60302 | +0.02474 | 220 | 0 | 5 | 2.4455 | 2.6000 |
| Span copy bias | 6.60410 | 6.64962 | +0.04551 | 218 | 0 | 7 | 2.4471 | 2.5600 |
| Separate gates | 6.58626 | 6.60672 | +0.02046 | 218 | 0 | 5 | 2.4523 | 2.5689 |
| Local mixer | 6.52708 | 6.54815 | +0.02107 | 215 | 0 | 6 | 2.4591 | 2.5444 |

[Profiles](round-b-120.json) · [Endpoints](round-b-512.json) · [Paired comparisons](round-b-pairs.json) · [Interventions](round-b-interventions.json)

A4 with the local mixer had 0.51% lower NLL and two more net answers than projection-only A1, with a 1.92% higher trainer bill. This comparison changes both the writer and reader. It was observed at equal positions without a registered cost crossing. It cannot isolate the effect of feedback. A further cycle would need a fresh layout, a matched local writer in both controls, and a reproducible training trajectory before interpreting small differences. No 2,048-update extension, confirmation pair or scale transfer was selected.

All four hardware profiles passed the original numerical tolerances. Each reported zero differences in replayed loss and gradient norm. The local mixer's maximum sampled state difference was 1.64 × 10⁻¹¹, and the other three recorded zero. All 40 live CPU exact indicators per model agreed with the GPU monitor. With feedback disabled, the four repairs changed a total of six four-token predictions without changing any language's exact count. The forced-page condition produced 3, 7, 0 and 4 exact answers for slots, span, separate gates and local mixing, respectively. This oracle removes the second historical page.

The four repair trials cost 10.27333 scheduler H100-hours including qualification. Across all 13 models, 26 allocations consumed 33.92 H100-hours. With the earlier campaign and independent scoring included, the cumulative charge was 183.64. No LaLand-V2 workers remained queued, running or restarting at reconciliation. All cases and saved weights remain private.

To reproduce the endpoint comparison, use the [pinned training imports](../../../experiments/icml2027/iterative/README.md#operator-commands) and the following commands. Omit `--repairs` from the second command to reproduce Round A. The intervention script accepts `--arm A4 --repair slots`, with span, split and local as the other repair choices.

~~~bash
python "$OPS/scripts/icml2027-iterative-review.py" --private "$PRIVATE" --commit "$COMMIT" \
  --steps 512 A4 A4-slots A4-span A4-split A4-local
python "$OPS/scripts/icml2027-iterative-pairs.py" --private "$PRIVATE" --repairs
python "$OPS/scripts/icml2027-iterative-replication.py" --private "$PRIVATE" --step 512
~~~

## Round A at 512 updates

![A4 has the lowest loss, A3 has the most recoveries and no arm leads both measures](round-a.png)

[Plot from published data](../../../scripts/icml2027-iterative-figure.py)

All nine arms finished 268,435,456 positions apiece in [cycle one](round-a-512.json). A4 led the language measure, while A3 recovered the most net answers. Every model selected the correct evidence page on all 40 probes. None improved ordinary language prediction by increasing the context from 4K to 16K on these suffixes. The costs include qualification and resumed training. The scheduler charged 23.64667 H100-hours across 18 allocations, bringing the cumulative bill to 173.36667. Rates and peaks below refer to the original 100 measured updates per arm.

| Arm | Positions/s | Peak GiB | 4K NLL | 16K NLL | Linked / 512 | EN net / 20 | ZH net / 20 | Scientific hours | Scheduler hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 355,108 | 72.27 | 6.56498 | 6.58686 | 220 | 0 | 2 | 2.4485 | 2.5756 |
| A1 | 357,711 | 72.28 | 6.55748 | 6.58181 | 218 | 0 | 4 | 2.4127 | 2.5200 |
| A2 | 355,501 | 72.50 | 6.58319 | 6.61211 | 217 | 0 | 3 | 2.4497 | 2.5778 |
| A3 | 353,388 | 72.04 | 6.62323 | 6.66331 | 222 | 2 | 8 | 2.4433 | 2.5378 |
| A4 | 352,925 | 72.04 | 6.54639 | 6.57657 | 215 | 1 | 5 | 2.4473 | 2.5733 |
| A5 | 349,079 | 72.22 | 6.60612 | 6.64148 | 221 | 1 | 8 | 2.4890 | 2.6022 |
| A6 | 307,471 | 71.97 | 6.57965 | 6.60820 | 222 | 1 | 8 | 3.2265 | 2.8689 |
| A7 | 308,175 | 71.93 | 6.61680 | 6.64419 | 219 | 0 | 8 | 3.2110 | 2.8378 |
| A8 | 354,599 | 72.04 | 6.62213 | 6.64615 | 217 | 0 | 4 | 2.4493 | 2.5533 |

### Paired development contrasts

[Paired counts and domain means](paired-512.json) · [Recompute from the nine private endpoints](../../../scripts/icml2027-iterative-pairs.py)

Positive gains favor the first model. The loss gain is relative to the second model. Net gain is in percentage points on the 40 probes, including removal controls. A ratio above one means the first model used more scientific hours. The table compares equal positions. It is descriptive and does not represent confirmation at a registered cost crossing.

| Pair | Change | NLL gain | Suffixes improved / 256 | Net gain (pp) | Cost ratio |
|---|---|---:|---:|---:|---:|
| A2 vs A1 | read versus projection | -0.460% | 125 | -2.5 | 1.0153 |
| A4 vs A2 | second adaptive read | +0.538% | 159 | +7.5 | 0.9990 |
| A4 vs A3 | query feedback | +1.302% | 215 | -10.0 | 1.0016 |
| A4 vs A0 | new reader versus S30 | +0.156% | 160 | +10.0 | 0.9995 |
| A5 vs A4 | four versus two reads | -0.987% | 56 | +7.5 | 1.0171 |
| A8 vs A4 | untied update | -1.058% | 62 | -5.0 | 1.0008 |
| A7 vs A4 | teacher supervision | -1.028% | 54 | +5.0 | 1.3121 |
| A6 vs A7 | latent denoising | +0.542% | 187 | +2.5 | 1.0048 |

The untied reader A8 had higher loss and recovered fewer answers than A4. A6 improved on its teacher-matched deterministic control A7 by one answer and 0.54% relative loss. Both incurred the same teacher preparation charge. Neither met the English recovery floor.

### Does feedback explain the difference?

A4 reduced loss by 0.54% relative to A2 and added three net answers, a gain of 7.5 percentage points. Their training clocks were within 0.1% of each other. This passed the prospective development screen for A5. The [four-read profile](a5-profile.json) then passed at 349,079 positions per second and 72.22 GiB peak board use with zero sampled replay drift. Qualification used another 0.70222 scheduler H100-hours.

The closer feedback control is A3. A4's loss was 1.30% lower than A3's, but it recovered four fewer net answers. It also trailed A3 by seven linked answers. The projection-only A1 achieved 6.58181 NLL, just 0.08% behind A4, and recovered four answers. All comparisons use one training seed and the same development layout.

| Intact prompt intervention | A3 exact / 40 | A4 exact / 40 | A3 answers changed | A4 answers changed |
|---|---:|---:|---:|---:|
| Live | 10 | 6 | 0 | 0 |
| Disable feedback | 10 | 6 | 0 | 2 |
| Disable memory | 0 | 0 | 40 | 35 |
| Disable pointer | 0 | 0 | 28 | 31 |
| Force the evidence page alone | 6 | 5 | 25 | 30 |

[All nine intervention reports](interventions-512.json) · [Run the diagnostics](../../../scripts/icml2027-iterative-interventions.py)

Across all nine CPU BF16 runs, the live exact indicators agreed with the GPU monitor on every prompt. Changed answers count any change to the four tokens compared with that model's live output. Disabling feedback left the exact count unchanged for every model and language. Among the five readers that use feedback, it changed 12 out of 200 generated answers. Disabling either memory or copying produced zero exact answers in all nine models. These are repeated measurements on just 40 prompts. Disabling the pointer or memory eliminated all its exact answers. These interventions support a dependence on copying and retrieved memory. They do not establish a recovery benefit from the evolving query. The forced condition removes the second historical page, so its performance can also reflect a changed evidence set.

### How well did A0 reproduce S30?

The new A0 and historical S30 training objectives matched exactly through the first update after the profile restart. Their first difference appeared at update 122. The ordered input files, packing, learning rates and all 225 optimizer counters agreed. At [128 updates](drift-128.json) A0's loss exceeded S30's by 0.00000355 nats and the relative weight difference in L2 norm was 0.00000967. At [512 updates](drift-512.json) A0's loss was 0.04024 nats lower and the relative weight difference reached 0.06198. The cause is unresolved. The historical run did not share the extra stop and restart at 120.

The 0.04024-nat replication gap exceeded the 0.03555-nat A4 advantage over A2. It gives a sense of how much two trajectories can differ under these conditions. It cannot estimate seed variance or replace a paired interval. Use the contemporaneous controls for comparisons. An exact replay of a single update does not establish identical training trajectories.

### Decision after Round A

Do not extend a model or freeze a confirmation pair on these results. A4's lower loss than A3 came with fewer exact answers. Its gain over A1 fell short of the 0.5% loss requirement. No arm reached four net recoveries per language. A4 had the same exact count with or without feedback. Keep confirmation, transfer, held-out benchmarks and paper claims on hold.

Use A4 as the common parent for single changes in the same cycle. Test attention to individual evidence slots and a separate contiguous copy bias for the gap between page selection and answering. Test recent and distant gates for the context penalty. Compare the gated local mixer separately for ordinary language loss. Each comparison keeps the original panel, retrieval budget and training order. A subsequent cycle requires a new development layout.

## Hardware qualification at 120 updates

Eight seed-42 readers completed the same 62,914,560 positions at 16K. All found the correct region in 40 of 40 binding probes. None recovered an answer. Every model predicted the 256 natural suffixes slightly better with a 4K prefix. These early checks qualify the hardware runs. Selection uses the later screen.

| Arm | Positions/s | Peak GiB | 4K NLL | 16K NLL | Linked / 512 | EN net / 20 | ZH net / 20 | Scientific hours | Scheduler hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 355,108 | 72.27 | 7.14918 | 7.15387 | 0 | 0 | 0 | 0.6291 | 0.7067 |
| A1 | 357,711 | 72.28 | 7.15427 | 7.16368 | 0 | 0 | 0 | 0.6237 | 0.6844 |
| A2 | 355,501 | 72.50 | 7.15489 | 7.16475 | 0 | 0 | 0 | 0.6363 | 0.7089 |
| A3 | 353,388 | 72.04 | 7.14777 | 7.15329 | 0 | 0 | 0 | 0.6288 | 0.6933 |
| A4 | 352,925 | 72.04 | 7.15682 | 7.16112 | 0 | 0 | 0 | 0.6263 | 0.7000 |
| A6 | 307,471 | 71.97 | 7.16509 | 7.16995 | 0 | 0 | 0 | 1.1858 | 0.7844 |
| A7 | 308,175 | 71.93 | 7.14737 | 7.15273 | 0 | 0 | 0 | 1.1896 | 0.7711 |
| A8 | 354,599 | 72.04 | 7.15408 | 7.16076 | 0 | 0 | 0 | 0.6262 | 0.6889 |

[Full precision](round-a-120.json) · [Read-only exporter](../../../scripts/icml2027-iterative-review.py)

Each worker used eight H100s at priority 4. Rates and peak board memory cover updates 21–120. The rate counts positions across the whole worker. Memory is the highest estimated usage of one board. The scientific clock includes the frozen teacher's 0.47738 H100-hours once per supervised arm, in addition to teacher execution during training. The scheduler charged 5.73778 H100-hours for these eight allocations, bringing total spending to 155.45778. The earlier teacher preparation appears once in the historical ledger.

On every worker the replayed second update agreed exactly on sampled weights, optimizer values, gradient norm and losses. Each audit checked 4,177,920 corrected mass coordinates with no flags. A0 reproduced S30's objective, answer loss, denoising loss, gradient norm and learning rate exactly through all 120 updates. A3 and A4 each used an estimated 1.34245 billion matrix FLOPs per position on the sampled update. The small loss differences provide no evidence for a feedback advantage at this stage.

## A4 interventions at update 120

[Diagnostic counts](a4-interventions-120.json) · [Intervention runner](../../../scripts/icml2027-iterative-interventions.py)

On the same 40 original prompts, disabling feedback changed zero four-token predictions. Disabling memory changed 33 and disabling the copy pointer changed 31. The forced-page diagnostic changed 24 answers and produced three correct first tokens. No setting got a whole answer right. The greedy CPU BF16 decoder stops after four answer tokens. Its live exact indicators agreed with the GPU monitor on all 40 cases. These are raw exact counts on intact prompts. Net counts in the training table subtract exact answers on a separate removal control. The forced condition supplies the correct historical page alone and is ineligible for model ranking.

## Live memory storage

[Byte counts](a4-storage.json) · [Storage runner](../../../scripts/icml2027-iterative-storage.py)

For a single CPU BF16 stream at 16,384 positions the archive occupied 8,454,144 bytes, the lexical index 6,291,456 and recurrent allocations 134,400. The archive was 790,528 bytes at 1,024 positions. Total storage also depends on allocation boundaries. At 16,352 positions the archive retained 10,526,592 bytes, more than at the next complete chunk. We count full underlying tensor allocations, including storage retained by views. This excludes transient tensors, model weights and allocator overhead. A fixed recurrent state does not imply constant memory.

Run both diagnostics with the training imports from the [operating procedure](../../../experiments/icml2027/iterative/README.md#operator-commands). They require the verified private development checkpoint and original monitor. Keep the raw inputs private.

~~~bash
python "$OPS/scripts/icml2027-iterative-interventions.py" --private "$PRIVATE" --pilot "$PILOT" --arm A4 --steps 120
python "$OPS/scripts/icml2027-iterative-storage.py" --private "$PRIVATE" --pilot "$PILOT" --arm A4 --steps 120
~~~
