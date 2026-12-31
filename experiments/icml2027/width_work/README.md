# Why the first 131K update is more than twice the work

The four cycle-four readers switch from a packed batch at 16K to serial streamed rows at 65K. **131K introduces another checkpoint level.** Under the early stopping pattern in the generated CPU controls, doubling positions from 65,536 to 131,072 raises the scheduled mean matrix work per update by **2.3904–2.3906×** and the number of full segment entries per rank from **64 to 188**. These are arithmetic predictions. A real 131K replay can falsify them.

This study uses [public aggregates](evidence.py) and [integer arithmetic](./__init__.py) only. It reads no cases or checkpoints, starts no trainer and grants no hardware or evaluation clearance. All 524K entries are schedule arithmetic.

## Measured transition

The [sustained windows](../stream_limits/README.md) cover 128 credited updates apiece, ending at 7,424 and 9,216. Each entry below gives 16K followed by 65K. The final columns come from a separate pair of [second-update warmup traces](../stream_accounting/cycle-four.json). Work comes from the instrumented update, elapsed time from its clean repetition. Ratios use physical positions throughout.

| Reader | Global positions/s | Periodic busy % | Mean used GiB | Matrix ratio | ATen calls ratio | Clean time ratio |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 349,925 → 75,128 | 98.9 → 47.8 | 71.44 → 8.08 | 1.360 | 21.02 | 4.86 |
| F2 | 347,369 → 73,708 | 99.0 → 48.2 | 71.15 → 8.13 | 1.358 | 21.09 | 4.76 |
| H1 | 355,934 → 72,367 | 98.6 → 48.3 | 71.10 → 8.16 | 1.362 | 20.78 | 4.95 |
| H2 | 352,799 → 71,727 | 98.8 → 47.4 | 70.92 → 8.20 | 1.360 | 20.85 | 4.95 |

[Profile endpoint samples](../activity_phase/summary.json) exceed matched periodic busy readings by 38.6–45.6 percentage points at 65K. Device busy time cannot establish SM occupancy or arithmetic utilization. At a constant time per logical matrix FLOP, the model would predict a 1.36× slowdown, well below the 4.76–4.95× measured on the clean repetitions. Serial dispatch, smaller products, repeated conversions, repeated masking and waits for uneven ranks warrant measurement. ATen calls include views. Hardware instructions, bandwidth and phase durations are unknown.

## Matrix derivation and checks

[Training](../training/execution.py) charges two FLOPs per matrix multiply-accumulate. Width 640, head dimension 64, total KV width 128, embedding width 256, 160 latent channels and 248,070 active output IDs fix all counts below. Each [clean layer](../../hl-block200/model.py) computes 32 exact scores per head and token, a linear read and a historical write. Each [causal layer](../architecture/decoder.py) computes 80 scores and a linear read. F has 28 causal layers. H moves 20 layers into the clean writer. Both use a local mixer with [128 by 383 padded attention tiles](../controls/attention.py). Both use 20 wide and eight narrow feedforward layers.

| Reader | Commit-only prefill | Training forward excluding vocabulary | Ordinary derivative excluding vocabulary | Inner replay excluding vocabulary |
|---|---:|---:|---:|---:|
| F1 | 1,703,936 | 285,070,528 | 570,238,080 | 209,163,776 |
| F2 | 1,703,936 | 285,252,224 | 570,601,472 | 209,163,776 |
| H1 | 203,943,936 | 283,278,528 | 566,654,080 | 207,371,776 |
| H2 | 203,943,936 | 283,460,224 | 567,017,472 | 207,371,776 |

The units are matrix FLOPs per physical position. [Commit-only prefill](../architecture/network.py) builds the writer, additive state, archive and postings. It skips reranking, the reader, decoder and head. Training already includes the writer. The [residual read](../cycle_four/reader.py) adds **181,696** per forward position with the same retrieved bank and one shared cell. The derivative is twice the forward body plus 98,048 for fused local score reconstruction and minus 1,024 because only one side of the [alignment product](../cycle_three/alignment.py) needs gradients. Each active target adds **127,339,520** per head forward and twice that for derivatives.

A streamed row repeats a full segment forward during backward. In the inner replay model, each layer stops before its last down or output projection, excluding 71,598,080 per position from a naïve repeat of those layers. Each target also repeats its head once. The sum recovers **all three measured matrix phases exactly** for all four readers at step 8,836 with 786,688 active targets. Only the combined grad-enabled phase was measured. Its split into segment and inner work remains a model.

The 16K ordinary forward implies 393,722 scored targets, consistent with all four derivatives. With [packed policy](../stream_accounting/__init__.py) retention of the local mixer plus 12 flat or 11 clean layers, the replay residual corresponds to keeping 48, 40, 88 and 80 complete 1,024-target tiles across eight ranks in F1, F2, H1 and H2. The eight-tile paired difference represents 1,989,680 FLOPs per physical position, larger than the second read's forward increment. These are equivalent counts inferred under the dynamic memory rule. Aggregate phases do not recover a per-rank tile schedule.

Independent checks match 32 [tiny CPU control](../stream_outer/work.json) rows and 24 outer bypass rows including sparse targets, plus all 16 [joint dispatch](../stream_joint/calls.json) maps. The tiny counter includes only `mm` and `bmm`. Its biased projections enter the derivative through `mm`, and its fused local products are excluded. No timing is scaled from these fixtures.

## Scheduled work

[Credited exposure](../continuity/exposure.json) supplies exact active target totals for each scheduled stage. Each global update has 12 plain and four linked rows. The [16 linked answers](../continuity/__init__.py) all lie in the final 2,048 positions. The other segments still run every layer, pointer and alignment, including a CE call on empty targets. The stage report bounds nonempty tile counts because individual math answer lengths are absent. It counts each credited position once, including the 20 warmup and 100 measured updates. On a clean two-allocation stage, [restart checks](../cycle_four/replay.py) add two discarded trials per allocation and one additional traced second update. These five extra executions, further pauses, development checks and I/O are outside the count table. They still incur cost.

| Positions per row | Segments / groups | Global positions per update | Scheduled updates | Rank entries nested / direct | Native matrix MFLOPs per position, F1 / F2 / H1 / H2 |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 16 / 1 | 1,048,576 | 2,048 | 64 / 64 | 1827.22 / 1827.95 / 1818.26 / 1818.99 |
| 131,072 | 32 / 2 | 2,097,152 | 512 | 188 / 128 | 2183.93 / 2184.83 / 2173.29 / 2174.19 |
| 262,144 | 64 / 4 | 4,194,304 | 256 | 376 / 256 | 2183.89 / 2184.79 / 2173.25 / 2174.15 |
| 524,288 | 128 / 8 | 8,388,608 | 128 | 752 / 512 | 2183.87 / 2184.77 / 2173.23 / 2174.13 |

For C segments per row, a rank processes two rows with C original and C segment replay visits each. Beyond one 16-segment group, the nested scenario adds C minus the number of groups per row. The last segment of each group is omitted, including all linked targets in that row. Full outer replay would raise the longer stage totals by about 1.09% relative to this scenario. [Direct execution](../stream_outer/README.md) keeps the original two-level sums and omits only the extra group replay.

Every 4,096-position visit sorts 7,936 lexical events. Training reranks 62 padded candidates per 32-token block and shares one exact bank. After segment i, counting from one, each archive has popcount(i) physical chunks. Each fetch gathers from every chunk, including invalid lanes. The combined logical gather output covers 65 ID pages and three K/V pairs per block per chunk. Equal-width appends copy twice the lowest set bit of i minus two segment equivalents. At 131K the nested per-row scenario writes **782.1 MiB** of merged K/V and ID payloads and gathers **845.4 MiB**, versus **645.0 and 568.3 MiB** under bypass. The retained forward K/V and posting boundary subtotal rises from **38 to 346 MiB**. These quantities exclude gradients, live workspaces and allocator overhead. [Geometry](../stream_geometry/audit.py) supplies an independent stack recurrence.

## What to measure next

At least four ranks must process two plain rows. The counts below cover one such rank at 131K through its backward. Each original 4,096-position segment contains 128 blocks and 256 pages with 16 CE tiles on a plain row. Table casts assume uncached BF16 autocast. Score and gradient fills refer only to causal masking. The matrix column compares all 512 credited updates, including linked rows.

| Treatment | Segment entries | Target nonzero | Table casts | CE calls | Flat score / gradient fills | Hierarchical fills | Matrix reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 188 | 188 | 4,032 | 4,032 | 14,112 / 3,584 | 4,032 / 1,024 | 0% |
| Joint native | 188 | 0 | 4,032 | 4,032 | 7,056 / 1,792 | 2,016 / 512 | 0% |
| Joint both | 188 | 0 | 2 | 3,008 | 5,264 / 1,792 | 1,504 / 512 | 13.93–13.95% |
| Outer cast | 128 | 128 | 2 | 3,072 | 10,752 / 3,584 | 3,072 / 1,024 | 16.34% |
| Outer both | 128 | 128 | 2 | 2,048 | 7,168 / 3,584 | 2,048 / 1,024 | 30.27–30.29% |

1. Check the first approved 131K trace against the predictions before profiling alternatives. Keep the current reader and training release fixed. Compare synchronized rank times, periodic busy samples, CPU dispatch gaps, CUDA event spans, peak reserved bytes and collectives separately.
2. Prioritize [one BF16 table cast per row](../stream_c4/README.md). Each FP32 to BF16 conversion reads and writes a logical 381,035,520 bytes. The model predicts two leases would avoid 544.4 GiB of conversion traffic at 65K and 1,430.1 GiB at 131K on this rank. Independent FP32 gradient edges remain. Physical DRAM traffic may differ.
3. Pair the same cast control with outer bypass at 131K. Separately compare [joint target indexing and masking](../stream_joint/README.md) against the matching native control. Each 12.5 MiB score tensor loses one mask pass, equivalent to 216.0 GiB of read and write work for flat and 61.7 GiB for hierarchical with native checkpoints, before layout costs. Try inner retention separately with peak memory checks. Joint and outer are distinct prototypes. All changes need authorized hardware, gradient, DDP and restart qualification.
4. Keep chronological order and global denominators. [Training](../training/train.py) sends int64 IDs and Boolean masks for two rows per rank, 18 times row width in bytes. Joint adds eight bytes per linked target for offsets, with an extra CPU pass over the Boolean mask. Plain offsets use a device range. The first backward uses DDP `no_sync()`. The second synchronizes gradients once with [64 MiB bucket configuration](../cycle_two/replay.py). The 200,526,883 trainable FP32 values represent 802,107,532 gradient bytes per rank per update. Bucket count, transport bytes, overlap and wait time require measurement.

## Reproduce

Run from `experiments/icml2027` on one CPU thread. No numerical libraries are required.

```sh
python -BS -m unittest discover -s width_work/tests -v
python -BS -m width_work | cmp - width_work/counts.json
```

For an already reviewed [width check](../width_checks/README.md), compare its global matrix count with the scheduled second update. This example accepts numeric aggregates only.

```python
from width_work import diagnose, trace

observed = reviewed["trace"]["matrix_flops"]
candidate = diagnose(arm, 131072, observed)
assert candidate["step"] == reviewed["trace"]["sample_step"] == 10884
assert candidate["implied_answers"] == answer_count
expected = trace(arm, 131072, answer_count, outer=candidate["scenario"])
assert sum(expected.values()) == observed
```

The inverse check searches three outer replay scenarios on the native path and enforces the scheduled task bounds. At 65K there is only one group. A mismatch calls for inspecting the measured phases and backend. A matching aggregate cannot establish the exact execution order or authorize a continuation.
