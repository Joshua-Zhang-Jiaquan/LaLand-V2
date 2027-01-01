# CPU time at fixed 262K continuation history

This measures the two neural lengths from [short_reader_262](../short_reader_262/DESIGN.md) on generated requests. It complements the likelihood study on separate inputs. The comparison is ineligible for model selection. It does not test long-context quality, free-running generation, production throughput or GPU acceleration.

## Frozen reader and inputs

Require caller-provided checkpoint, boundary and final decision SHA-256 values for cycle-four F2 at step 11,650, seed 42. Use the existing eligibility checks including the 262,144 primary gate and separate 131,072 probe before loading the weights. Read only the corresponding training evidence and checkpoint. No development examples, pilot corpus, confirmation or test cases enter the requests.

| Path | Neural prefix | Continuation prefix | Queries per block |
|---|---:|---:|---:|
| S | 3,840 | 261,888 | 2 |
| L | 261,888 | 261,888 | 2 |

Reserve 256 positions in the 262,144-slot horizon. Use 64 forced decisions for this timing comparison. For each request independently generate 261,888 integers from [16, 8192) with NumPy PCG64 seed 42. The repeat input replaces the last 16 positions by positions 32 through 47 and accepts positions 48 through 111. The clean input keeps the prefix unchanged and accepts the next 64 draws. Require one 16-token remote match per repeat decision and no match for clean. Start posterior log odds at zero. Compute each real greedy decision and score before accepting the forced ID. Commit both completed blocks.

## Admission and measurement

Reuse the [matched attention setup](../aligned_span/DESIGN.md). Require batch one, single-thread CPU inference, BF16 autocast without parameter caching and a fresh request-local replica for each prepared call. Use incremental projection and feed-forward work, fixed attention dimensions and the original pointer computation. Replay both input types at both neural lengths against their own native decoder with ordinary FP32 weight storage and no preconversion. Require exact dense and pointer traces, causal postings against a direct scan, FP64 distribution checks, cursor agreement and two matching clean carry digests. Count actual query and projection calls. Record conversion work, replica storage, decoder scratch, retained carry tensor storage and continuation index counts outside timing. These components do not measure peak memory.

Time only the repeat input. Exclude one SL warmup pair. Keep every measured pair in SL, LS, LS, SL order. Each treatment is first twice and the average order index is equal. Record paired process CPU and wall-clock nanoseconds at six boundaries from immediately before setup through replica preparation, prefill, first decision, remaining 63 decisions and synchronous release. Include setup and release in the total. Exclude checkpoint loading, pre-request garbage collection, dense checks, memory inspection and result hashing. Require every request to reproduce its own audited work and decisions. Discard an interrupted run in full.

The primary measure is the median across four pairs of 100 × (1 − S/L) for total process CPU time. Report each pair, median and range for both clocks and all phases, also giving L/S ratios and per-path median durations. Positive savings favor S. Four orders of a single generated request on a shared host cannot establish a confidence interval or savings on other inputs. No earlier timings enter the calculation.
