# Synthetic H100 qualification for long-context operators

This package runs a fixed set of synthetic checks on a single node with eight H100s. It performs zero optimizer updates. It has no corpus, model weights, checkpoint or user-configurable shape input. The largest context has 65,536 positions. The CLI cannot schedule work, authorize training, run a 524K evaluation or establish full-model speed or quality.

## Launch contract for the approved operator

Use the absolute canonical path to the approved, immutable release. Copy the source pin into the reviewed launch specification **before** allocation. The launch must read that preapproved value. A digest computed anew from the worker's files would fail to establish release identity.

```bash
CLI="$RELEASE/experiments/icml2027/long_probe/qualify.py"
python -I -B "$CLI" --print-source-sha256
```

Within the allocated eight-GPU node, set `PIN` from that specification and `OUT` to a new absolute canonical directory outside the release. Its parent must exist. Run once with automatic restarts disabled.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --no-python python -I -B -u "$CLI" --source-sha256 "$PIN" --out "$OUT"
```

Rank zero writes only `summary.json` and logs its SHA-256 after a byte-for-byte readback and arithmetic check. Set `HASH` to the logged value. The following verifier runs offline with Python's standard library.

```bash
python -I -B "$CLI" --source-sha256 "$PIN" \
  --verify-summary "$OUT/summary.json" --summary-sha256 "$HASH"
```

The launch requires one shared map of eight visible H100 devices with compute capability 9.0, BF16 support, at least 32 GiB total and 8 GiB free on each device. Each rank binds its local ordinal and limits PyTorch's CUDA caching allocator to a quarter of device memory. This limit excludes driver and external allocations. The report gives the smallest total capacity seen across ranks. Ranks exchange numeric summaries over Gloo. They never exchange tensors from an experiment, input IDs, logits or per-rank traces.

## What each measurement means

All eight ranks execute every case concurrently with different synthetic seeds. The seed is `130127 + 257 * case_index + rank`. Index order starts at zero and follows the correction list, dense shapes, prefix variants and archive grid in `schema.plan()`. Each archive method reuses the same inputs and upstream derivatives. Every reported `sum_` field totals the eight workers and every `max_` field takes their maximum.

* **Corrected memory.** Five cases cover additive writes, initial gates, sustained decay, high write contrast and adversarial cancellation. Each rank evaluates 128 mass coordinates and 160 queries in the last read. The inputs use BF16 quantization with FP32 state and input derivatives. An independent FP64 replay skips the three exact writes while preserving all forget factors. It checks the surviving state, a scalar projection's K/V derivatives, query mass and final read. A separate positive FP32 replay measures forward error. The mass flag fires at or below 16 FP32 epsilons times the old coordinate. A small read error can coexist with negative background mass. A stress-case failure remains a failure even if replay is stable.
* **Dense bias.** Rectangular grouped-query attention uses 10 query heads, two K/V heads, head width 64 and shapes 4,096 × 8,192 and 128 × 65,536. Record a native constructor conflict under the arithmetic observer separately. A temporary process-local factory disables dispatch modes solely during creation of the lazy lower-right mask. The observer still sees the real attention and its derivatives. Compare two clean passes and the observed pass. Check first, middle and last rows against direct FP32 prefix attention, and mutate future values. For query length Q and key length K, the visible pairs per head equal `Q*(K-Q) + Q*(Q+1)/2`. The verifier reconstructs logical matrix work using 4 times head width forward and 10 times head width backward per visible pair. It also compares the unmasked rectangle. These are arithmetic estimates.
* **Prefix isolation.** Two randomly initialized, frozen tiny models use a single encoder and decoder layer, a two-round deterministic persistent state, a 64-dimensional copy head and gated memory. They pair lexical routing with masked decoding or indexed routing with AR. The prefix commits 61,440 clean positions in 4,096-token cuts. Mutate the target at zero-based position 17 of the next block and the entire suffix. Compare page choices and scores with the original and the deployed clean-prefix API. These are two boundary checks. They cannot establish general causal correctness.
* **Differentiable K/V reads.** Compare the original full-history archive, a sparse adjoint and a grouped sparse adjoint. The eight grid cases include empty reads, duplicate hot pages, a prior differentiable cache, two independent streams, 2- and 4-head payloads and nested checkpoint replay. Each read takes one recent page and two older slots with replacement, except the explicitly empty case. K and V are independent BF16 leaves with independent BF16 upstream derivatives. Check every output and every input derivative against the original. For two coordinates of each payload, a contiguous CPU FP64 table and independent index addition check values and accumulated gradients, including the prefix. The sampled oracle cannot prove every derivative in isolation. Only first-order derivatives are in scope.

The timing loop covers the **archive operators only**. It excludes case construction, correctness checks, CPU references, training and evaluation. Each method runs two warmups and five measured intervals. A host barrier precedes each interval, and device synchronization ends it. CUDA events split forward and backward. Wall time includes launches, host overhead and synchronization. Each interval reports the maximum per metric across ranks, so forward and backward maxima may come from different workers. The summary gives median interval maxima, worst wall time and maximum allocator peaks. Extra bytes are peak active allocations above the resident pre-interval inputs. Reserved bytes include allocator caching. Ratio denominators are the same case's original method. Method order is fixed. These short timings do not measure persistent throughput, board usage or statistical significance.

## Independent receipts and failure semantics

The entry point hashes the sorted, explicit list of 33 Python files in `qualify.FILES`. Only `experiments/icml2027` and `experiments/hl-block200` source dependencies are included. The pin is the SHA-256 of compact JSON pairs `[relative_path, sha256(file_bytes)]`. Tests, documentation and unrelated workers are outside the digest. The bootstrap must itself come from the approved release. Isolated Python ignores caller import paths, and the loader executes pinned bytes without bytecode caches. Unknown siblings such as `training.train` are rejected. Only the arithmetic observer and fused-work formulas come from the training package. Hardware, Python and third-party libraries remain runtime dependencies.

The offline verifier checks the source and receipt digests, fixed case set, output and gradient counts, rank aggregate bounds, timing reductions, ratios, success flags and canonical JSON. It cannot independently authenticate the hardware or recover omitted worker observations. The report never contains an authorization to train.

* `complete` means every case returned measurements. Inspect `derived.checks` and `derived.diagnostics` individually. A negative measurement can be a completed result. In particular, a constructor conflict and a successful scoped workaround are reported separately.
* Archive acceptance requires bitwise agreement with the original in each test, zero invalid accesses, exact sampled forward values and sampled gradient relative L2 at most 0.05. The original is repeated as a control for CUDA reduction variation. A mismatch warrants investigation even when the numerical error is small.
* Dense acceptance requires the reconstructed counts, unchanged forward and future-prefix values, at most 0.01 absolute reference error and at most 0.01 relative L2 gradient discrepancy for both clean and traced executions. Bitwise gradient agreement is tracked separately. Prefix acceptance requires exact routing, admissibility, target independence and argmax agreement with at most 0.05 live-score deviation.
* Correction acceptance requires valid exact banks, no flagged coordinates or nonpositive query masses, and at most 0.0001 error for state relative L2, maximum relative query mass, maximum absolute score and gradient relative L2. The positive replay diagnostic applies the same forward tolerances.
* A recoverable worker exception records only a coarse category and the number of affected ranks, skips that measurement on all ranks, and preserves subsequent diagnostics. Any such outcome gives `incomplete` and a nonzero launch exit after publishing the partial receipt. Admission failures, process loss or a failed rendezvous can prevent publication.

## CPU checks

Run from the merged project root. The tests use tiny synthetic CPU shapes, a temporary isolated source fixture and a two-process CPU Gloo failure and recovery check.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD" \
python -m pytest -q -p no:cacheprovider experiments/icml2027/long_probe/tests
```

The CPU suite validates the harness. H100 equivalence, timings, memory and long-stage training remain separate evidence requirements.
