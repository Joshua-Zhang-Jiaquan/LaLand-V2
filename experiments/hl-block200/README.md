# H/L 200M masked-block pilot

[Progress and inventory](../../results/hl-block200/README.md) · [Previous 4K control](../../results/hl-nex-context/ROUND2.md) · [Context target](../../results/hl-nex-context/PLAN-512K.md)

Train two components together from scratch. Determine whether limiting the total weight of summarized history helps the generator use distant evidence without losing short-context quality. The earlier Muir experiment retains its own checkpoints and evaluation protocol. No Muir weights, FP8 kernels or auxiliary 524K diagnostic jobs participate here.

## Two matched arms

- H owns 99,511,040 parameters. Its 20 clean encoder layers commit 32-token blocks. The planner sees only completed blocks. It reads a positive-feature FP32 prefix state and searches the entire earlier archive for four completed 128-token regions plus eligible pages from the open region. Fine ranking shortlists 16 pages and selects two 16-token reads. The most recent page is included separately. Their contributions are omitted or subtracted from the linear background before the exact read.
- L owns 100,124,800 parameters including the shared 256-dimensional token table and tied projection, counted once. Its eight denoising layers consume the prefix plan and noisy block. Training samples one of four corruption levels. Generation begins with 32 masks, fixes the prefix selection and uses four reveal passes. Total unique parameters are 199,635,840. Both sides use width 640 and 10 query heads with two KV heads. Input IDs are Qwen uint32, with 248,070 clean output classes and mask ID 248,319.
- A retains the learned BF16 attention calibration. B multiplies the background coefficient by `min(1, exact_count / max(1, background_count))` before joint normalization in H and L. Everything else is shared, including the deterministic initialization, rows, corruption keys, matched evaluation inputs and greedy decoding schedule. The detached router teacher is derived from each arm's own attention. This experiment does not test learned decay.
- [model.py](model.py) adapts the BF16 training source at revision `8fe745d5f050973bcd384f5bf0f7ffdb523c17db`, original model SHA-256 `1f04278d609fbd45ffc6ab4ddcd3409dbf5148fbbbe28c6e38c739126468113b`. Streaming uses 4,096-position segments with differentiable carry and nested recomputation. Global search is tiled. The exact archive grows with sequence length and the search still scans earlier regions. Long-context cost and capacity require measurements.

## Position ledger

| Width | Global rows per update | Updates | Positions |
|---:|---:|---:|---:|
| 16,384 | 32 | 8,833 | 4,631,035,904 |
| 15,936 budget adjustment | 16 | 1 | 254,976 |
| 65,536 | 16 | 2,048 | 2,147,483,648 |
| 131,072 | 16 | 512 | 1,073,741,824 |
| 262,144 | 16 | 256 | 1,073,741,824 |
| 524,288 | 16 | 128 | 1,073,741,824 |

Each arm first gets the same 128 updates or 67,108,864 positions. Resume the winner with optimizer and cursor intact at update 129. Its ceiling is exactly 10,000,000,000 input positions, including its screen. The losing screen brings the maximum total to 10,067,108,864. This counts input exposure. Masked targets, synthetic labels and unique natural tokens are different quantities.

The screen has 3,072 plain and 1,024 linked rows. Move the 16 answers in each linked row to block boundaries so the question is visible before generation. Continuation uses packed same-domain Nex-N3 documents with controlled span, two-hop, arithmetic and update inserts. English, Chinese, math and QA sampling weights are 1134, 925, 1127 and 910. Sources are drawn within domain according to the earlier 16K inventory, redistributing if a source runs out. Documents are filtered against prior sources, hash reservations, exclusions and a seen ledger. A constructed 524K sequence does not establish natural-document coherence at that length.

**Loss normalization caveat.** The original screen multiplies the mean of plain row **sums** by 0.99, the mean loss per linked answer token by 0.01, and the row-mean router loss by 0.05. The logged denoising CE divides the plain loss by sequence width, while the optimized loss does not. The coefficients therefore do not give linked labels 1% of a per-token mixture. The performance revision keeps the exact objective for continuity. A change to plain-token normalization would need a separate comparison. AdamW uses 64 warmup updates, peak LR 0.0003 and cosine decay to 10%.

## Eight-H100 performance revision

The first worker trained one row at a time, four times on each device per 16K update. The replacement packs three plain rows and one linked row per rank for one forward and backward, with a single DDP synchronization. Keep the original global rows, global answer count, per-row corruption seeds, 524,288 positions per update, full gradients and AdamW state. Rank placement and reduction order change, so numerical equivalence is tolerance-based. The streamed path remains available for the partial and longer updates.

The first eligible training batch also serves as an uncommitted calibration batch. [pack.py](pack.py) warms up and measures eight configurations with different numbers of encoder layers retained, CE chunk sizes and memory limits for retaining CE activations. Each candidate uses all eight ranks without gradient synchronization or an optimizer update. A local allocation failure rejects that candidate on all ranks. The worker considers candidates within 6% of the highest measured calibration throughput and prefers 91.8% to 95.5% estimated peak board use across the node, then favors candidates above 90%. If none pass the safety checks it uses the previous path. CUDA allocator limit is 94.7% of device memory. A separate process samples physical GPU busy time, memory and power every two seconds. Calibration estimates exclude collective communication and cannot establish steady-state utilization or tensor-core efficiency.

A checkpoint from either the original published trainer or the first packed worker is accepted only by the pinned source digest with matching configuration, tokenizer release, data cursor, world size, model and optimizer state. The first packed update triggers a new checkpoint and records the original source and checkpoint hash. Later resumes must match the new trainer digest.

## Development decisions

1. Score 64 documents per domain with matched 4K and 16K suffixes. Report mean fully masked block CE, first-slot CE, first-slot accuracy and background share. Only earlier complete blocks condition each prediction. These scores cannot be compared directly with autoregressive perplexity.
2. At update 128 compute a 10,000-draw paired bootstrap stratified by domain for A minus B 16K block CE. Prefer the lower CE if the 95% interval excludes zero. Otherwise use total net exact recovery and then lower accumulated GPU-hours. This chooses one training candidate, without establishing statistical superiority in the tie case.
3. At each stage boundary require 14/20 correct coarse region selections and at least two net four-token exact recoveries in **each** of English and Chinese. Net subtracts exact matches when evidence is removed. Also report actual fine page hits, overwrite and unrelated-key controls. The 4K language CE in each language must stay within 2% of both the selected screen and the prior stage. Recheck at 131,072 before advancing beyond 64K. At 524,288 all 40 development probes have gaps greater than 262,144. This is a pilot gate, separate from formal confirmation or a Qwen comparison.
4. A failed gate saves the checkpoint and holds the curriculum. No automatic substitutions, independent diagnostic launch, confirmation, test, 1B-model scale-up or production release.

## Reproduction

Use Python 3.11 or newer, PyTorch 2.8, NumPy and pytest. Run in this directory. The first three tests need no Nex data or GPU.

```bash
sha256sum --check files.sha256
OMP_NUM_THREADS=1 python -m pytest -q test_pilot.py
OMP_NUM_THREADS=1 python check_ddp.py
OMP_NUM_THREADS=1 python check_16k.py
```

On an authorized host, set V to the private parent of hl-round2, hl-next16, hl-cache-fe920d6 and hl-pilot-fe920d6. The builder needs PyArrow, tokenizers, pyahocorasick and this repository's laland.curation. The following commands illustrate a fresh workspace. The screen preparation refuses an existing directory. The builder verifies existing releases on restart.

```bash
set -eu
umask 077
W="$V/hl-block200"
mkdir -p "$W/src"
cp *.py files.sha256 launch.sh "$W/src/"
export PYTHONPATH="$W/src:$(cd ../.. && pwd)"
python data.py "$V/hl-next16" "$V/hl-round2/panel" "$W/screen"
python build.py "$W" >"$W/build.log" 2>&1 &
python -m pytest -q test_pilot.py >"$W/test.log"
python check_ddp.py >"$W/ddp.log"
python check_16k.py >"$W/check16.log"
# After long-dev and the first training release are available
python ../../results/hl-block200/audit.py "$W" "$W/inventory.json"
```

The private controller runs `python -u "$W/src/dispatch.py"` with the authenticated qz CLI and the prior project's submission template. It requires clean completion and matching checkpoint receipts from all four 4K arms, the old diagnostic hold, valid screen hashes and test logs. It counts all project jobs and shared BF16/V2 jobs, including queued jobs. Other projects on the same cluster count once they leave pending or queued status. It checks for a single V2 allocation and the shared 16-card limit before submission. The scheduler may change other jobs after this snapshot. It requests priority 4 and verifies the scheduler response. A local wait has no cluster job ID.

The worker records training.jsonl, dev reports and SHA-256 checkpoint receipts under run/A and run/B. It verifies reload at step 2, retains both screens, stage endpoints, per-stage best and recent recovery points. Source and consumed release digests must match on restart. A missing bundle or planned 46-hour stop permits a new allocation. An ambiguous submission or failed worker requires review. Create `$W/pause` to stop dispatch and request a checkpoint stop. Create `$W/pause-build` to stop preparation between bundles. Never publish the job templates, raw records, credentials or checkpoint payloads.
