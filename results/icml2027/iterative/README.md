# Can a second query improve recovery?

[Design and controls](../../../experiments/icml2027/iterative/README.md) · [Historical finalist scores](../DAY-2026-12-30.md#independent-scoring-at-matched-cost) · [Development ledger](../STATUS.md)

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
