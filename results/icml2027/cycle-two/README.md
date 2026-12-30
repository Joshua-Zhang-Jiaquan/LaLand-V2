# Second cycle of reader experiments

[Design](../../../experiments/icml2027/cycle_two/README.md) · [Previous cycle](../iterative/README.md) · [Qwen3.5-4B protocol](../../../experiments/icml2027/qwen4b/README.md)

## Hardware qualification at 120 updates

Eight runs on the same new development panel and seed 42 reached 62,914,560 positions each. Every arm found the correct historical page on all 40 retrieval probes. None recovered a complete answer. The two supervised models predicted the first token most often. Denoising increased 16K loss by 0.87% relative to the deterministic teacher control. Evolving the query in H2 reduced loss by 1.30% relative to a fixed query and 0.31% relative to one read. The corresponding second flat read reduced loss by just 0.023%.

| Arm | 4K NLL | 16K NLL | First / 40 | Net EN / 20 | Net ZH / 20 | Linked / 512 | Positions/s | H100-hours incl. teacher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 7.06874 | 7.07722 | 2 | 0 | 0 | 1 | 350,951 | 0.6401 |
| F1 | 7.07175 | 7.07657 | 2 | 0 | 0 | 0 | 351,049 | 0.6368 |
| F2 | 7.07041 | 7.07498 | 1 | 0 | 0 | 0 | 349,548 | 0.6460 |
| H1 | 7.21038 | 7.23382 | 4 | 0 | 0 | 2 | 357,948 | 0.5684 |
| H2 | 7.20190 | 7.21130 | 5 | 0 | 0 | 0 | 355,863 | 0.5690 |
| HF | 7.30707 | 7.30646 | 2 | 0 | 0 | 0 | 355,855 | 0.5688 |
| HT | 7.16968 | 7.17806 | 7 | 0 | 0 | 1 | 309,129 | 1.1176 |
| HD | 7.23860 | 7.24057 | 7 | 0 | 0 | 0 | 307,990 | 1.1284 |

The table compares equal positions. The training rate covers 100 updates after 20 warmups on eight H100s. The cost column includes pre-existing teacher training for HT and HD. Actual additional scheduler use was 5.5111 H100-hours across the eight allocations. Peak reported board use was 72.47 GiB. Initial replay passed on all ranks. The next checkpoint tests restart stability on a new allocation. No eligibility for scaling follows from these early scores.

[Verified hardware summaries](arms-120.json) · [Paired differences](pairs-120.json) · [Qwen3.5-4B audit](qwen4b-audit.json) · [Base audit](qwen4b-base-audit.json)

Both reference checkpoints passed the offline integrity and standalone rotary checks. Long-context model execution, serving and external benchmark comparisons remain open.
