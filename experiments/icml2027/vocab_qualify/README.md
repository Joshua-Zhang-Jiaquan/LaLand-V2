# Synthetic H100 vocabulary operator qualification

This is the operator check proposed in [vocab_probe](../vocab_probe/README.md). It instantiates the tied embedding, projections and copy head of the 200M research model. A run performs **zero training updates**. It does not load a corpus, development case, model checkpoint, optimizer or training worker. There is no submission command, automatic retry, promotion rule or change to any earlier release.

Choose one candidate per reviewed invocation. The baseline always runs the frozen model's original CE. The three candidates use [the retained BF16 implementation](../vocab_probe/buffered.py).

| Mode | Backward computation |
|---|---|
| `native` | Recompute native FP32 log-softmax on each row tile |
| `anchor` | Reconstruct FP32 log probabilities using a saved maximum and its log probability |
| `fused_anchor` | Reconstruct with the Triton GPU kernel, then use the native derivative |

All candidates reuse the ATen log-softmax derivative. No approximate exponential or sampled vocabulary is allowed. An H100 pass applies only to the chosen mode, recorded software build, precision settings and hardware.

## Operator contract

Use one approved 8-H100 node, the existing shared admission lease and a 30-minute outer time limit. The scheduler owner remains responsible for the project, reservations, shared cap and complete billed duration. A full allocation can cost four GPU-hours. The process accepts exactly eight local ranks, no automatic retries and H100 devices with 75–81 GiB of memory. Each process additionally limits the PyTorch allocator to 65% of its board.

Start from an independently reviewed, immutable release with the normal `files.sha256` manifest. Supply the previously recorded SHA-256 of those manifest bytes. Computing a fresh pin on the worker would defeat the independent review. The worker checks the manifest, listed files and module locations. The source inventory includes the lazily imported reconstruction kernel even when testing the native operator. The verifier needs a checkout with the same operator source and pinned dependencies. Keep operator outputs in private storage outside the release. Use a fresh, canonical absolute directory with an existing parent.

The following commands run **inside** a separately authorized allocation. They do not submit one.

```bash
cd "$RELEASE"
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --module vocab_qualify run --mode "$MODE" --release-sha256 "$RELEASE_SHA256" --out "$OUT"
```

Keep compilation caches outside the release. The Triton interpreter is disabled for worker runs. Rank zero prints the SHA-256 of `complete.json`. Preserve this digest independently in the operator receipt. Retain the original manifest identity, chosen mode, source commit, allocation identity and scheduler bill separately.

Verify on CPU with the same reviewed source and Python paths.

```bash
python -m vocab_qualify verify --mode "$MODE" --release-sha256 "$RELEASE_SHA256" \
  --out "$OUT" --expected "$COMPLETE_SHA256"
```

`started.json` marks a one-shot attempt. `trace.json` contains private per-rank measurement arrays. `complete.json` binds the trace and reconstructed aggregate. The verifier checks both digests, source inventory, worker identities, ordering, counts, memory and timing constraints, then recomputes the summary from the trace. The pin establishes consistency with externally reviewed output. It cannot independently attest to the physical allocation.

Read both `verified` and `passed`. A verified failed attempt returns status 2 with its reason and incomplete stage. An invalid command can also return 2. The first missing or rejected case identifies where to investigate. A failure in setup can precede the first listed case. If the 1,660-second soft deadline interrupts a cell, only finished cells enter the trace. A watchdog exits at 1,790 seconds. A hard timeout, interrupted process, unsupported device or absent terminal receipt provides no qualifying result. Preserve the failed attempt and never reuse its directory.

## Numerical gates

All checks and timings use the released projection, checkpoint replay, BF16 table cache, separate FP32 master casts and pointer mixture. Fixed rank-specific seeds generate the same inputs for both paths. The full head has 248,070 active vocabulary columns, 248,320 embedding rows, embedding width 256, hidden width 640 and copy width 64.

1. For 1, 31, 127, 128, 129, 1,023 and 1,024 selected rows, test both direct logits and the complete head. Direct tests include tied and competing maxima, ordinary and large scores, repeated target IDs, both vocabulary endpoints, ignored rows, zero derivatives and signed nonuniform weights.
2. Exercise valid duplicate support, a valid pointer with no matching ID and no available page. Check each FP32 CE and pointer loss, the signed objective, direct BF16 score derivatives, hidden gradients, both FP32 master gradients, pointer source gradients and every copy parameter. When all three support types occur, require nonzero gradients through the copy path.
3. Add two 1,055-target cases to cross the 1,024-row checkpoint boundary with a 31-row tail. Compare both fixed and increased retention. Repeat all checks for the four full synthetic layouts below.
4. Run the original twice. Compare the candidate at 64, 128 and 256 rows per tile. Any nonfinite value, unexpected dtype, signed-zero discrepancy, native drift, candidate drift or wrong checkpoint replay count blocks timing. A failure on one rank stops the suite for all ranks.

## Measured operator workload

The four layouts split **246,997 synthetic targets** across eight ranks, with five ranks scoring 30,875 and three scoring 30,874. Each processes 30 full chunks and a tail of 155 or 154 rows. The counts come from the conditional memory model in [the original CPU study](../vocab_probe/README.md). These are prescribed scenarios. The individual S17 and S21 retention counts have not been measured here.

| Layout | Retained chunks per rank, original to candidate | Original replayed targets | Candidate replayed targets |
|---|---:|---:|---:|
| S17 fixed | 10 → 10 | 165,077 | 165,077 |
| S21 fixed | 8 → 8 | 181,461 | 181,461 |
| S17 payload budget | 10 → 19 | 165,077 | 91,349 |
| S21 payload budget | 8 → 15 | 181,461 | 124,117 |

Each layout runs at all three tile widths. An isolated forward and backward pass after clearing cache supplies the live allocator and reserved peaks. Per rank, neither peak may increase. A conservative board estimate adds the higher external occupancy observed immediately before and after the pass to peak reserved memory. At or above 96.8% the run fails. External occupancy can change between samples. NVTX ranges mark these isolated passes for separately approved profiling. DRAM transfers, tensor-core activity and individual kernel time remain unavailable here.

For each passing cell, 20 warmup pairs precede 100 measured pairs. The order alternates on every pair. Gloo synchronizes ranks outside the timed interval. Time covers the entire synthetic tied head, copy mixture, reductions, checkpoint recomputation and backward pass. It excludes setup, cold memory checks, reference construction, equality checks, rank synchronization and reporting. Every measured output is rechecked after the stream and host timers stop. The reference retained for these checks stays out of isolated memory measurements.

Replay rejects a CUDA interval longer than its observed wall interval plus one microsecond and 0.1% for clock differences. It also rejects allocator records above the 65% cap, a memory failure with the wrong rank list, or a claimed successful run at or beyond the soft deadline.

The verifier takes the maximum over ranks separately for each arm and interval. It reports the mean synchronized wall and CUDA stream times. Fractional operator speedup is the ratio of summed baseline wall times to summed candidate wall times minus one. The paired 95% interval resamples ten consecutive 10-pair blocks with replacement 10,000 times. Vocabulary matrix FLOPs count 2 × 256 × 248,070 × (three times all targets plus replayed targets). This logical count excludes the rest of the head and measures no hardware throughput.

## Decision boundary and CPU tests

A pass permits review of the synthetic operator only. It cannot demonstrate faster training or qualify a new model release. A separately approved disposable full-update replay would need the original masks, dynamic retention, optimizer, clipped gradients and complete memory profile. The original 2% full-update throughput and positive confidence-bound criteria still require independent replication on a second allocation before adoption.

```bash
export CUDA_VISIBLE_DEVICES=""
python -m vocab_qualify cpu --mode native
python -m vocab_qualify cpu --mode anchor
python -m pytest -q experiments/icml2027/vocab_qualify/tests
```

These CPU tests use tiny generated tensors, a metadata-only full parameter inventory and invented timing records. They exercise the replay checks without a GPU, external service, scheduler or corpus. They do not execute the Triton GPU kernel.
