# Packed path measurements and limits

## Reproduction

Run from the repository root using the [architecture environment](README.md). The script uses one CPU thread and artificial tokens. It never reads a data release or a checkpoint.

```bash
python experiments/icml2027/architecture/tests/profile_cpu.py --prefill --repeats 3
python experiments/icml2027/architecture/tests/profile_cpu.py --pair-gain --repeats 7
python experiments/icml2027/architecture/tests/profile_cpu.py --pair-steps --arms hybrid --repeats 5
```

On Dec 29, 2026 the measurements used PyTorch 2.8.0a0+5228986c39.nv25.06, FP32, one random 16,384-token row, a 96-token vocabulary and policy `[2, 1536, 64]`. Each arm got one warm-up. The hybrid arm uses gated memory, the four hash tables, both router losses, H/L, token diffusion and a persistent tied two-round deterministic cell. The latent arm changes the cell to velocity prediction and uses random detached synthetic targets. The flat AR arm disables H, uses evidence-only supervision, and refines locally. The profiler checks finite losses and gradients. Model quality, DDP speed, optimizer time, teacher extraction and real vocabulary costs are outside this CPU test.

## Paired packed comparison

The gain teacher can read the detached positive feature map already built by the writer. On a later streamed segment it recomputes candidate features to avoid an archive of expanded features. The packed and recomputed paths were alternated on the same inputs and weights. The paired comparison uses process CPU time because other workers share the machine.

| Median elapsed CPU time | Recomputed features | Reused features |
|---|---:|---:|
| Baseline gain labels, 7 pairs | 141.31 ms | 48.91 ms |
| Hybrid gain labels, 7 pairs | 148.71 ms | 55.29 ms |
| Latent gain labels, 7 pairs | 148.86 ms | 58.41 ms |
| Hybrid forward and backward, 5 pairs | 1,365.09 ms | 1,242.62 ms |

Every paired gain label and scalar objective was identical. This specific hybrid CPU check reduced training time by 9.0%. The gains depend on the kernel, vocabulary and shape. Verify with synchronized H100 updates before adopting a throughput estimate.

## Full-path checks

The table reports medians of three independently timed forward and backward calls in milliseconds. Timers overlap inside the nested breakdown. Forward and backward medians need not sum to the median total. Independent passes on a shared host varied substantially, so the columns cannot establish a speedup.

| Arm | Initial 736e6ec forward | Backward | Total | Packed revision forward | Backward | Total |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 557 | 647 | 1,203 | 484 | 696 | 1,180 |
| Hybrid | 633 | 701 | 1,322 | 678 | 924 | 1,602 |
| Latent | 635 | 752 | 1,387 | 1,184 | 1,411 | 2,595 |
| Flat AR | 499 | 1,056 | 1,556 | 759 | 1,398 | 2,157 |

The following single-call wall times in milliseconds are a prefill sanity check from 736e6ec. They exercise tied depth extrapolation with random weights. No retrieval trial or held-out example was evaluated.

| Persistent arm | 4K ×2 | 8K ×2 | 16K ×2 | 32K ×2 | 64K ×2 | 64K ×1 | 64K ×4 | 64K ×8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 65 | 130 | 260 | 522 | 1,050 | 1,025 | 1,110 | 1,230 |
| Latent | 68 | 134 | 267 | 542 | 1,083 | 1,067 | 1,157 | 1,252 |

Local refinement runs only when scoring or generating, so its standalone commit timing omits those rounds. These short CPU probes cannot establish the 16K–524K serving exponent.

## Work and memory accounting

For fixed widths and 32-token blocks, the shared recurrence costs linear work in sequence length. A block reads up to 48 exact historical tokens alongside 32 local slots. The hidden linear mixer costs work proportional to the requested rounds and the square of the latent width per slot. It reuses a single bank. The exhaustive region scan still compares each block to a growing prefix, with quadratic total work in the number of blocks. The indexed route sorts each segment independently and probes at most 64 IDs per query. Its newest-ID tables use 1.0625 MiB per stream. The functional scatter copies the tables when inserting a segment. Merging and gathering the archive add logarithmic overhead in the number of segments. The host option includes transfer costs.

For the 200M gated model, projected logical bytes per position are 512 for BF16 K/V, 128 for FP64 gate logs and 32 for FP32 routing keys. This excludes the index, fixed recurrent states, allocator rounding, transient merges, working tensors and autograd. It assumes one stream and a full archive.

| Positions | K/V | Gate logs | Routing | Total |
|---|---:|---:|---:|---:|
| 16,384 | 8 MiB | 2 MiB | 0.5 MiB | 10.5 MiB |
| 65,536 | 32 MiB | 8 MiB | 2 MiB | 42 MiB |
| 131,072 | 64 MiB | 16 MiB | 4 MiB | 84 MiB |
| 262,144 | 128 MiB | 32 MiB | 8 MiB | 168 MiB |
| 524,288 | 256 MiB | 64 MiB | 16 MiB | 336 MiB |

The 1B template doubles the K/V and gate-log terms. At 524,288 positions this yields 656 MiB per stream. The FIFO control bounds physical residency while losing direct access to evicted pages.

## H100 risks and candidate policy

- Start the 200M H/L qualification at four 16K rows per rank, with three plain and one linked. Use the historical candidate `[12, 1536, 64]` and compare a smaller `[12, 1024, 60]`. A 1,536-row FP32 tensor of 248,070 logits occupies 1.42 GiB before log-softmax and backward workspaces. Reducing that chunk to 1,024 rows cuts this tensor to 0.95 GiB.
- For a single stack the first policy element retains former encoder layers at the start of the decoder. Their larger exact attention maps warrant an initial `[8, 1024, 60]` check. AR scores every plain position. Its vocabulary work rises relative to the expected 62.5% of plain positions masked by four diffusion levels.
- BF16 packed CE reuses a 121 MiB vocabulary cast across chunks, with independent gradient casts for FP32 accumulation. CPU tests compare every gradient with independent casts for retained and checkpointed logits. Gain supervision tiles across independent blocks to cap each expanded feature tensor around 128 MiB. The cap applies to a single tensor.
- The execution risks include the active-target index synchronization, high vocabulary bandwidth, duplicate computation under activation checkpointing, pinned teacher residency, FP32 state contractions and FP64 log prefixes. Before sustained work, check allocation peaks including non-PyTorch use, replay, finite gradients and synchronized timing including collectives. The highest-throughput safe policy still needs hardware evidence.
