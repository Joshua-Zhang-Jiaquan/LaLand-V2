# LaLand-V2 on a training cluster

The release contains code, configuration and tests. The 30B corpus, pretrained weights and cluster allocation are separate. Nothing starts on clone or installation. Each phase in [the launcher](scripts/30b.sh) must be invoked explicitly.

## Install and inspect

Use the same checkout, Python 3.11+ and compatible CUDA-enabled PyTorch on every node. Install the platform's PyTorch build first. From the repository root, install the remaining dependencies. The following checks perform no optimizer updates.

```bash
umask 077
python -m pip install -e '.[hub,test]'
python -m pip check
python -m pytest -q tests/test_readiness.py tests/test_release.py tests/test_data.py tests/test_model.py tests/test_parallel.py
python -m laland.audit
python -m laland.schedule --out runs/planned
```

Use shared paths visible at the same location on all nodes. The examples use one node with eight GPUs. Choose the actual worker count and provide enough memory for FP32 parameters and optimizer state, gradients, teacher, checkpointed activations and recurrent state. Reserve separate storage for compressed SQLite staging, the final store, profile and training snapshots. The flat arrays alone need roughly 70 GB with a 10% reserve. Each full snapshot can exceed 14 GiB. Five milestones, two periodic snapshots and a temporary file can coexist. Stage the SQLite database on a filesystem that supports SQLite locking and atomic renames.

```bash
export DATA=/shared/laland/n3
export EXCLUSIONS=/shared/laland/exclude.txt
export OUT=/shared/laland/full
export PROBE=/shared/laland/probe
export GPUS=8
export CAP=1048576
```

For multiple nodes set `NNODES`, `NODE_RANK` (zero-based), `MASTER_ADDR` and `MASTER_PORT` on each host. Use equal GPU counts per node. Run preparation, packing and evaluation once. Run each distributed phase on every node, using the same paths and settings.

### Hardware check without training

Run this on every intended host with the same settings you will use later. Single-device launches use Python directly. Distributed launches use torchrun. Choose a free `MASTER_PORT` for concurrent jobs, including single-node multi-GPU jobs.

```bash
bash scripts/30b.sh hardware
```

This command checks native CUDA BF16, performs a small matrix multiplication and verifies an NCCL reduction across workers when distributed. It prints the software and device layout. It needs no corpus, creates no checkpoint and performs no optimizer updates. Model memory, throughput and restart behavior still need a separate probe.

## Prepare and pack once

Use approved [Nex-N3 access](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData). Authenticate through the machine's secret manager or `hf auth login`. Never include a token in a tracked file or command argument. Set `LOCAL_N3` to the root of a local pinned export containing `<config>/*.parquet` to skip Hub downloads.

Build a combined exclusion list for every planned evaluation suite before preparing the corpus. This example combines the pinned [GSM8K test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) with additional private exports. Supply the actual export paths. JSONL accepts question, problem, prompt, ctx, input or context fields. Plain text accepts one stem per line. The tool refuses to overwrite an existing list.

```bash
python -m laland.exclusions --gsm8k /shared/benchmarks/*.jsonl --out "$EXCLUSIONS"
bash scripts/30b.sh prepare
bash scripts/30b.sh pack
```

Preparation inspects at least 10,000 rows across multiple shards per source. Review the counts and quarantines in `$DATA.staging/inspection.json`. It fits a stratified train-only 2 GiB BPE sample, freezes the tokenizer and continues streaming until all eleven sources meet their observed token requirements. Separate targets cover held-out EN/ZH and intact QA with a reserve (`RESERVE=0.1` by default). Each QA source must supply its early-stage 4K and 16K needs and the full-run quota plus reserve in records of at most 65,536 tokens. This protects the shortest fallback while keeping the same tokenizer and corpus. For example, MegaScience LongCoT needs 989,992,060 such positions with the default reserve. Start a fresh staging directory if preparation began under the older thresholds. Original text is preserved. Matching uses normalized question stems, explicit solution delimiters, embedded benchmark matching, URL and family fields and shingle similarity. Undelimited or paraphrased problems still need review.

Run one preparer per output. If interrupted, rerun the identical preparation command. Selection cursors and family records commit together every 2,048 raw rows. Resuming reopens the current shard and skips its committed rows. Interrupted inspection, BPE fitting or export restarts that phase. Existing completed outputs are protected. Changed inputs or settings need a new staging path. Keep the staging directory private until verification finishes.

Packing reads and hashes the exported store and simulates all 45,805 updates without a model. Review `$DATA/packing-$CAP.json` and the source and task shortfalls. A report binds the corpus digest, cap and sampler sources. At the default cap the audit also replays the 64K and 128K alternatives from the end of C and the 512K alternative from the end of D. This reuses the shared sampler prefix, including queued records. Review all three `fallbacks` entries. Recreate old reports before using this release. A valid report does not establish retrieval quality. The sampler searches for existing worked arithmetic solutions and repeated numeric fields within web passages. It keeps the original answers and skips claimed records on subsequent reads, including after restoration. Review `linked` and `linked_shortfalls` in the main report and each fallback.

### Minimum curriculum coverage

Each task must retain **at least 90% of its scheduled linked positions** across the full run. This allows limited substitution when the source lacks valid evidence. Only verified cloze examples may replace other tasks. Each transfer must be recorded and preserve the source budgets. The rule applies independently to every required cap. A surplus in another task or schedule cannot cover a deficit.

The [validator](laland/release.py) reconstructs demand by replaying the window lengths and task selection for that cap. It rounds each minimum up to a whole position. The table shows the default 1M schedule.

| Task | Requested positions | Minimum positions |
| --- | ---: | ---: |
| Delayed span (cloze) | 1,302,708,224 | 1,172,437,402 |
| Related passages | 814,006,272 | 732,605,645 |
| Delayed math | 651,853,824 | 586,668,442 |
| Changed values | 488,308,736 | 439,477,863 |

During full packing and production, each substitution permanently reduces the achievable total for its task. The run stops as soon as the remaining windows cannot bring a task up to its minimum. Restoring a checkpoint carries forward the substitutions already made. Independent sample batches can omit tasks and cannot certify full coverage.

If a schedule fails, inspect the reported task, cap and position counts. Check the supply of eligible evidence in the relevant sources, correct the data or construction issue and rerun `bash scripts/30b.sh pack`. Regenerate reports from earlier revisions before launching.

## Hardware validation on the target devices

**The probe performs four separate optimizer updates outside the production budget.** Use a fresh probe directory. The first invocation runs a 4K foundation update. A second invocation restores its snapshot and exercises both teacher paths and a 64K linked update with 16K gradient segments. The `check` command performs no updates. Run it on every target node. It checks the actual workers against the recorded probe, validates each stage and its active losses, and verifies the final checkpoint against its registry, content digest and run metadata.

```bash
bash scripts/30b.sh probe
bash scripts/30b.sh check
```

The release check and the production trainer both require this evidence. Retain `train.jsonl`, `checkpoints.json` and `step-00004.pt` together in `$PROBE`. Keep the same Git revision, source files, framework versions, CUDA device identities, worker order and node layout. Host and device identifiers are hashed. A changed target or legacy probe needs a new probe before training. Use a persistent allocation if your scheduler rotates hosts. The context cap may change when using a verified fallback.

The local leader on each node verifies the production store. All ranks compare the manifest digest, model size, variant, phase, cap, precision, parallelism, stop step and output directory before allocating the model. For restarts each rank also hashes its resume file, so allow time for shared storage reads. The release check compares the probe location and hardware identity across workers before rank zero validates the probe checkpoint. Resolve any reported differences on the named ranks before relaunching.

Review the peak allocation across workers, gradient synchronization time, replay counts and elapsed worker time in `$PROBE/train.jsonl`. Confirm adequate headroom before the full run. Context traffic counts received tensor payload bytes across ranks. Its rate uses update wall time. It excludes metadata and transport overhead. Numerical ranges sample up to 64 observations per rank and update, including checkpoint recomputation. Dictionary effective rank uses the Gram participation ratio. The score margin is the last selected score minus the first omitted score. Cholesky failures write a rank-specific failure report. Monitor external device memory and networking independently.

## Start and resume only when authorized

The following commands spend the training budget. The launcher rechecks the data, packing report and recorded CUDA BF16 probe, then stops at the requested update. Use the same checkout, devices, model size and distributed layout as the probe. Direct production launches also require `--probe` and validate it before allocating the model.

```bash
UNTIL=45000 bash scripts/30b.sh train
```

After an interruption, pass the latest complete `step-*.pt` via `RESUME` with the same output directory. The C and D gates require paired observations and the exact B reference. Run each evaluation on one GPU before starting the next distributed command.

```bash
python -m laland.evaluate --data "$DATA" --checkpoint "$OUT/step-45000.pt" \
  --reference "$OUT/step-42000.pt" --length 131072 --out "$OUT/gate-131072.json"
RESUME="$OUT/step-45000.pt" UNTIL=45500 bash scripts/30b.sh train

python -m laland.evaluate --data "$DATA" --checkpoint "$OUT/step-45500.pt" \
  --reference "$OUT/step-42000.pt" --length 524288 --million-dry-run --out "$OUT/gate-524288.json"
RESUME="$OUT/step-45500.pt" UNTIL=45805 bash scripts/30b.sh train
python -m laland.schedule --cap "$CAP" --realized "$OUT/realized.csv" --out runs/reconciled
```

If C fails, export `CAP=65536` for the remaining stages. If D fails after a successful C, export `CAP=524288` to substitute 128K for 1M. Use the original full packing report for either fallback. The launcher finds the default `packing-1048576.json` when no cap-specific file exists. Set `PACKING_REPORT` explicitly for a custom path. Keep the stage B, C and D files. Use the [held-out evaluation instructions](README.md#evaluate-and-gate-context-extension) for final comparisons.
