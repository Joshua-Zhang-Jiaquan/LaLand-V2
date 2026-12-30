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

## Decision after 512 updates

**Move to a final development cycle.** Both second reads increased 16K loss and lost two net answers against their respective single-read controls. Every model found the correct page 40 times, and every model had higher loss at 16K than at 4K. The flat single read F1 improved 16K loss by 2.00% relative to B0 at similar trainer cost, but added only one net answer and recovered none in English. No evolving reader qualifies for confirmation. Reserve longer training for a reader that demonstrates a joint benefit.

| Arm | 4K NLL | 16K NLL | First / 40 | Net EN / 20 | Net ZH / 20 | Linked / 512 | Profile positions/s | H100-hours incl. teacher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 6.57440 | 6.59091 | 13 | 0 | 3 | 218 | 350,951 | 2.4758 |
| F1 | 6.43931 | 6.45890 | 16 | 0 | 4 | 219 | 351,049 | 2.4938 |
| F2 | 6.50058 | 6.51304 | 6 | 0 | 2 | 216 | 349,548 | 2.5082 |
| H1 | 6.95797 | 6.97690 | 9 | 1 | 5 | 220 | 357,948 | 2.2226 |
| H2 | 6.98541 | 7.01142 | 9 | 1 | 3 | 239 | 355,863 | 2.2245 |
| HF | 6.97669 | 6.99490 | 6 | 1 | 5 | 218 | 355,855 | 2.2166 |
| HT | 7.03431 | 7.06179 | 14 | 0 | 7 | 237 | 309,129 | 2.9883 |
| HD | 7.03804 | 7.05522 | 5 | 0 | 2 | 216 | 307,990 | 3.0023 |

H2 improved the linked diagnostic by 19 of 512 over H1. It lost two primary recoveries. In the [H2 intervention](h2-interventions.json), disabling feedback changed one four-token prediction without affecting the number correct. Disabling either memory or the pointer removed every exact answer. The CPU replay agreed with the GPU on all 40 exact indicators. The stored 16,352-position carry used 18,414,208 bytes, including 10,526,592 archive bytes and 6,291,456 index bytes.

The denoising update reduced loss by 0.093% relative to its deterministic teacher control and lost five exact answers. Neither supervised variant recovered any English answers. Their scientific costs include the same previously trained teacher. The [earlier H2 advantage over fixed queries](pairs-120.json) reversed. At the one-hour trainer crossing, H2 recovered six answers against H1's one. Both exceeded the scheduled cost point by more than 6% during scoring. That early gain did not persist.

The 16 allocations together used 20.16 scheduler H100-hours. Cumulative spend reached 203.80. Every two-update restart replay passed the original tolerances. The largest sampled state difference was 0.00000247 or less, and the largest metric difference was below 0.000035. Replay was not bit-identical. The next [alignment experiment](../../../experiments/icml2027/cycle_three/README.md) isolates pointer addressing from the effects of a second read.

[Checkpoint and replay measurements](arms-512.json) · [Paired differences and shared text losses](pairs-512.json)

### Shared-text diagnostic

The [primary 4B reference](qwen4b-development.json) scored 0.5645 bits per byte on 16 unsealed development documents at 4K. F1 scored 2.3435 and F2 scored 2.3620. All 16 prefix, target and byte identities matched. The best 200M model still required 4.15 times as many bits per byte. The reference ran in CPU BF16 and the readers in GPU BF16. These sample losses do not measure the transfer model, benchmark accuracy, 524K performance or serving cost.

The [paired intervals](intervals-512.json) use 10,000 document resamples, stratified by domain or language. With one seed they describe only case variation. Selection on these same development results prevents interpreting them as confirmatory evidence.
