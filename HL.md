# H/L Revision 1

[**Nex-N3 pilot results on 8 H100s**](results/hl-nex-pilot/README.md) include the training curves, per-step metrics, memory benchmarks and checkpoint recovery history. See the [recovery and H-gradient audit](results/hl-nex-pilot/REVIEW.md) and [exact pilot trainer](experiments/hl-nex-pilot/README.md).

This branch adds an opt-in model family to the [original V2 baseline](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/tree/7552709). Original V2 still uses `laland/recipe.json`, its own tokenizer and `scripts/30b.sh`. Keep historical runs on their original revision because the V2 hardware proof includes the executing code. Use a fresh data and output root for H/L. No existing V2 weights or proofs are compatible.

The first experiment asks whether a slower concept network improves the token model enough to cover its extra cost. The H/L schedule starts at 4K. It has no automatic 30B launch.

| Preset | Token owner L | Concept owner H | Total |
| --- | ---: | ---: | ---: |
| Tiny | 42,704 | 88,427 | 131,131 |
| Pilot | 297,911,232 | 244,742,217 | 542,653,449 |
| Full | 2,019,822,080 | 3,478,344,825 | 5,498,166,905 |

The [model](laland/hl_model.py) reuses the stock Muir layers. The full L stack divides after layer 16. H observes the midpoint at positions 0, 8, 16 and so on. A direct concept plus two rounds of refinement guide L's next eight predictions. Only synthetic slots run in reverse. L owns the tied vocabulary projection. H owns the bridge, four-page read, planner and scalar feedback gate. Each owner must remain below four billion parameters. The supplied specification was the reference for this port. The companion source was unavailable for numerical comparison. The shared core averages the two scan directions. Reference parity still needs checking if the original prototype becomes available.

## Install and verify without training

Use Python 3.11 or newer and a compatible PyTorch build. Install the target platform's CUDA PyTorch first. The wheel constrains tokenizers to the 0.21–0.23 series because 1.0 lacks the trainer import used by the V2 reader. The following commands perform no optimizer steps. The paired check temporarily writes both sets of untrained weights, about 2.2 GB for the pilot or 22 GB for full FP32.

```bash
umask 077
python -m pip install -e '.[hl,test]'
python -m pip check
python -m pytest -q tests/test_hl*.py
python -m laland.audit
python -m laland.schedule --out "$(mktemp -d)/v2"
bash scripts/hl.sh audit --size full --trace-length 256
python scripts/check_hl_pair.py --size pilot
python scripts/check_hl_pair.py --size full
bash scripts/hl.sh train --size pilot --variant iterative --dry-run
```

The [CI workflow](.github/workflows/hl.yml) installs a wheel outside the checkout. The H/L tests include gradient comparisons and synthetic state writes. The stock unfiltered test suite includes optimizer updates and tokenizer fitting. Use the H/L selection above during a training hold.

The full 256-position shape trace gives about 2.0185 projection GMAC per position for L, 2.4524 with direct H and archive, and 2.4747 with two deterministic rounds at stride eight. These estimates exclude recurrent matrix operations, routing scores, sampling, cache movement and communication. Actual cost and quality remain open.

The audit also estimates FP32 layer inputs retained by activation checkpointing for one document. At 1,048,576 tokens in the full stride-eight model, an unsegmented pass would retain 311 GiB of these inputs. Segment replay limits this component to about 1.215 GiB. Weights, optimizer state, gradients, recurrent boundaries, teacher targets, archive, temporary buffers and collective traffic require additional space. Only measurements on the target hardware can verify the 70 GiB peak limit.

## Supply the Nex input

Use a local pinned export of Nex Qwen3.5 text tokens. Keep every declared path relative to the input JSON or use an absolute path visible to all workers. The reader maps little-endian uint32 shards and preserves the supplied document boundaries and special tokens. It never downloads or fits a tokenizer.

The tied embedding has 248,320 physical rows. The packer derives `text_vocab` from the pinned tokenizer including added tokens, requires contiguous IDs starting at zero and verifies the round trip of 65,536 and the highest assigned ID. For example, the [Qwen3.5-35B-A3B-Base tokenizer at 0f08130](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/tokenizer.json) defines 248,066 IDs. Use the exact tokenizer from the Nex export. The reader rejects unassigned text IDs. Training and evaluation exclude the unused rows from cross-entropy, and generation masks their logits. The checkpoint and serving export preserve the usable range.

H/L stores, release receipts and checkpoints are bound to the source digest. Repack from the pinned inputs into a new directory after this change and retain older artifacts separately. Never edit an old manifest to make it pass. This revision also records the rank and local parameter shapes in every recovery file. Keep an older H/L run on its original revision.

Generate a small example of the file layout for inspection.

```bash
example=$(mktemp -d)
bash scripts/hl.sh fixture --wide --out "$example/raw"
bash scripts/hl.sh inspect --manifest "$example/raw/input.json"
bash scripts/hl.sh pack --manifest "$example/raw/input.json" --context 32 --out "$example/packed"
bash scripts/hl.sh inspect --manifest "$example/packed"
```

The fixture tests uint32 storage at 65536 and the physical row boundary 248319. Only IDs assigned by the pinned tokenizer may appear in production text. A fixture cannot pass a production release check. For actual data, prepare the input manifest with these fields.

| Field | Required value |
| --- | --- |
| schema, dtype, special_tokens | `hl_nex_u32_v1`, `<u4`, `as_stored` |
| revision, fixture, vocab, raw_tokens | Source revision, false, 248320 and exact token count before exclusions |
| shards | Array of objects containing unique string `id`, `path`, `sha256` and integer `tokens` |
| index, exclusions, holdouts | Each is an object with `path` and `sha256` |
| tokenizer | Tokenizer JSON path and SHA-256, `family` set to `qwen3.5`, immutable `revision`, and `probes` keyed by english, chinese, math and code. Each probe has a literal `text` and expected integer `ids` array |

Supply a Parquet document index with UTF-8 columns `document`, `group`, `source`, `split`, `shard`, integer `offset` and `length` in tokens, and `masked` as a list of half-open document-local target ranges. Use an empty list for all-target prose. Assign duplicate groups and splits before windowing. Every declared shard must be indexed without gaps. Use the eleven original Nex source names in [the V2 recipe](laland/recipe.json), with their actual Nex proportions from the export. Splits are train, dev, confirmation and test. The optional `task` field defaults to plain. Linked records must already be verified logical examples containing evidence and appropriate masks.

Holdouts JSON requires a nonblank string `revision`, the literal JSON boolean `"complete": true` and an `intervals` array with shard, start, end and split (validation, confirmation or production). Quoted flags and integer flags fail validation. List any shards with unresolved provenance in the optional `unresolved_shards` array. Every shard ID must appear in the input inventory. The packer excludes enclosing documents and duplicate groups. Supply a combined benchmark exclusion file using the [existing stem format](laland/curation.py). Verify the source mapping, exclusions and holdout provenance independently. The manifest cannot discover a missing benchmark list or undocumented old data split.

Run `inspect --manifest INPUT.json`, then `pack --manifest INPUT.json --out NEW_STORE --seed 42`. Inspect the resulting store directory. Packing scans the index, checks content hashes and duplicate groups, builds SQLite window and mask tables, replays the order independently and publishes atomically. Keep raw inputs alongside the store. Plan for the SQLite index, temporary sorting, and the full uint32 source footprint. A 541,918,044,671-token inventory would require about 2.17 TB just for token bytes. The final split ledger determines usable positions. Keep the same revision and corpus throughout a comparison.

Repack H/L stores with this revision. Both packing passes count active targets after masking the first position of each piece. Every complete global batch must have at least one active target, including batches beyond the profiling prefix. Every linked example must also have a target to receive curriculum credit. The ledger contains per-batch counts and the manifest records their digest. Store open and resume verify the counts against the global window schedule. A trailing partial batch cannot fund a step. Regenerate release proofs and evaluation reports for the new source identity.

The training split reports `scheduled` totals over complete batches and `tail` totals for the leftover windows. Both include positions and active targets by source and domain. Every one of the eleven Nex sources must have a scored target over the scheduled range. The check applies to the full production store if it has complete batches, the actual training interval from the branch or stage start through the requested stop, and each planned extension and fallback. A single batch or a short resume suffix can cover fewer sources. A store with no complete batches supports evaluation only.

The read-only `check` reports cumulative, remaining, unused and tail counts. Each run attempt records these counts in `schedule-ATTEMPT-STOP.json`. The interval uses zero-based global batch offsets within the current store and excludes the stop offset. Compare the resulting exposure with the declared source mixture before launch. Presence alone cannot establish that mixture.

## Devices and launch contract

The hardware phase tests native BF16 and NCCL without model updates. Configure `GPUS` per node, `NNODES`, zero-based `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` on each host. With those settings applied, run `bash scripts/hl.sh hardware` on each intended node. No command launches automatically. The launcher accepts at most 16 workers. Use equal local worker counts. Keep the same installation, devices and worker ordering for a proof and the subsequent run.

**Only after authorization**, `probe`, `profile` and `train` perform real updates. Their GPU paths have not been exercised on this development host. Do not use them during a training hold. The command interface below documents what the target allocation must verify.

| Phase | Inputs and effects |
| --- | --- |
| probe | Use a fresh `--out`. One update, atomic save, actual restore, second update and validation. Diffusion also checks teacher loss and sampled-plan validation. |
| profile | Use a new `--out` and `--probe DIR`. Run 20 warmup and 100 measured updates including restart. The memory gate rejects peaks above 70 GiB reserved per worker. |
| check | Supply `--out RUN_DIR --probe DIR --profile DIR` and the exact proposed training options, including `--resume STEP_DIR` for a restart. This read-only check verifies the destination, pair, inventory, attempts, timing and live layout. Zero updates. |
| train | Supply both proof directories and a unique output root. Recheck release evidence. `--steps` is the absolute stop. Use `--resume DIR/step-00000954` with the original output root, foundation, seed, horizon and data for recovery. |
| export | `--checkpoint STEP_DIR --out NEW_DIR` verifies and copies L and H. Only the matched pair and its manifest are served. |

Each experiment uses `--size pilot|full --variant low|slow|iterative|diffusion --data STORE --seed N --micro N --steps STOP --horizon END`. Keep the horizon fixed across arms. Use separate roots for each seed, variant, data revision and attempt. The pilot uses DDP for multiple devices. Full uses FSDP with eight-way sharding on one or two eight-GPU nodes. The code owns whole logical documents on one rank. Context-parallel transfer and resharded restart are disabled. Very long examples may exceed device memory. Test memory before allocating a longer stage.

The trainer rechecks the destination while holding the writer lock. A fresh run must have no existing run metadata, logs, checkpoints or receipts. On resume, use the latest complete pair in the original root with a cumulative stop beyond its step. Workers check the sampler cursor, scheduler and rank state and agree on the snapshot and consumed token count. A fresh log starts with `restored=null`. A fork or restart reports its source step only on the first subsequent update.

Before launch, every worker opens its store and verifies the foundation and any parent locally. A missing mount or invalid file causes all workers to report the failing rank. Check the file on that worker before retrying. Probe and profile also check their entire planned interval before the first update.

The recovery check compares consumed positions against the current batch ledger and all consumed ancestor prefixes, excluding padding. It tests RNG state on isolated generators and checks AdamW ownership, parameter order, shapes, step counts and finite moments without creating an optimizer. It checks eight-way shard coverage and replica agreement when sharded. The trainer additionally compares the saved shapes with the live parameter views after wrapping. A real interrupted restart on the chosen layout is still required to demonstrate next-update equivalence.

Set the same `--save-every` on all workers, including the probe, profile and subsequent run. The default is 250 steps for pilot and 500 for full. Worker agreement, release evidence and resume bind the effective interval. A checkpoint is also saved at validation and the requested stop.

The 4K batch has 128 windows and 524,288 scheduled positions. At 16 workers, microbatch one implies eight accumulation rounds. The checkpoint carries the exact cursor and real positions. The log separately reports active targets, padding, source counts, per-domain CE, gradient norms, archive use, teacher work, communication diagnostics, memory and throughput. Use the profile's wall time for end-to-end cost. Gradient payload size estimates exclude transport overhead.

| Nominal cumulative tokens | Absolute step | Scheduled positions |
| --- | ---: | ---: |
| 0.5B | 954 | 500,170,752 |
| 2B | 3,815 | 2,000,158,720 |
| 10B | 19,073 | 9,999,745,024 |
| 50B | 95,367 | 49,999,773,696 |
| 100B | 190,735 | 100,000,071,680 |

Begin with a fresh L foundation. Use `--foundation STEP_DIR` to fork L, its moments and the identical data position into matched continuations. Compare low (A) with slow and `--no-history` (B), then slow and `--history` (C), iterative (D) and diffusion (E). Use `--no-velocity` for the auxiliary-loss control. Frozen L calibration for E reads only training examples. The larger causal control F uses `low --larger-low` from scratch. Set its stop from measured GPU-hours. Run the first screen at seed 42, confirm the selected comparisons at seeds 43 and 44, and report all outcomes. Only scale the surviving controls to 10B and then fresh full-size weights. Longer schedules and stride or round changes require independent funding and evidence.

A run writes `run.json`, `train.jsonl`, a checkpoint index and atomic step directories. Keep the best validation, endpoints and latest two complete steps. A directory without `complete.json` is unusable. After a hard interruption verify no workers still own the output before clearing a stale `.writer`. Preserve the last complete pair. A changed source digest, mixed pair or missing shard fails verification. Persist the scheduler receipt and cluster monitoring logs with each attempt.

## Evaluation and context promotion

Packing requires active targets in English, Chinese, math and QA in every production split. Validation first reserves a scored window for each domain, then fills the fixed budget in replay order. A missing domain or an insufficient budget fails validation. Probe and profile receipts must contain finite positive losses for all four domains at each validation point.

Use `evaluate --checkpoint STEP_DIR --data STORE --suite development --controls --out REPORT.json` after supplying a real checkpoint. Confirmation and test are separate suites. Choose `--draws` before a diffusion comparison. Controls change the gate, plan ordering and archive separately. Use `report --runs INDEX.json` with a JSON object whose `pairs` list contains pairs of relative candidate and control report filenames. Optional `failed` entries retain outliers and failed runs. The report resamples paired examples by domain with 10,000 draws and can resample multiple seeds hierarchically. For confirmation, use one candidate and one control across seeds 42, 43 and 44. Each pair must share its foundation and milestone. Keep the data, token masks, tokenizer, source, precision, horizon and draws fixed. Each arm must retain its own model, configuration, history and velocity settings. The report rejects fixtures and reused checkpoints. Recreate older reports with the new evaluator to record this metadata. A confirmation quality result still needs a cost decision.

Long-context transfers require `--parent STEP_DIR`, the original foundation if applicable, `--context LENGTH` and `--extension PLAN.json`. Preserve the original optimizer horizon. Plan JSON has `cap`, `positions`, an optional `linked_positions` budget and a `stores` map from other required cap strings to directories relative to that plan. The selected cap uses the current `--data`. Supply separately prepared, non-overlapping records for each extension. Use 16K, 64K, then a 128K gate before longer work. The 512K gate checks capacity for 1M. Use `evaluate --suite gate --reference FROZEN_4K_STEP --data FROZEN_4K_STORE --length LENGTH` with the parent checkpoint. Record the report path in `gate`. The checker recomputes both language decisions. Fallbacks use 64K, or 128K after failing only the 1M gate. Each applicable replay must retain at least 90% of every linked task and preserve its position budget. The ordinary 4K comparison makes no long-context claim.

Include `ancestors`, the ordered list of all earlier store directories relative to the plan, starting at 4K and ending with the immediate parent. Include each completed stage, even when a fallback repeats a context length. Retain its manifest and SQLite ledger. The checker matches their hashes against the checkpoint history and checks document IDs, duplicate groups and token-content hashes for every candidate store. Earlier held-out or excluded records cannot enter training. Earlier consumed training records cannot reappear in training or evaluation. Unused training records remain eligible. Use stable corpus-wide document and group IDs.

Freeze `linked_positions` before preparing the stores. Omitting it schedules every position as linked. For a mixed 16K extension, an example plan is `{"cap":16384,"positions":67108864,"linked_positions":16777216,"ancestors":["../4k"],"stores":{}}`. It schedules 1,024 linked windows among 4,096 total. Align total positions to whole updates and linked positions to full windows at every required cap. Reserve enough scheduler horizon to finish the extension and at least 120 steps for its profile.

Every applicable cap must provide at least 120 complete updates and fit the remaining horizon. Compute updates as `positions / (cap * max(16, 524288 // cap))`. For example, a 1M stage needs at least 2,013,265,920 positions. That budget takes 120 updates at 1M, 960 at 128K and 1,920 at 64K. Reserve at least 1,920 updates after the parent for this example. The profile uses a separate output directory and replays the prefix.

For each cap, `laland.hl_context.requests(cap, linked_positions)` yields the required task sequence independently of the data. Match it in packed order using `span`, `related`, `math` and `update`. Plain records may fill the rest of the budget. A cloze (`span`) substitution spends part of the requested task’s allowance. Missing or extra linked windows fail replay. Proofs include the budget, task demand, actual counts and shortfalls for each cap. Resume verifies the same plan and store hashes. Finish the prior extension before advancing.

Long documents use 4,096-token segments. The [replay implementation](laland/hl_segments.py) saves one state per 16 segments on the host and reconstructs each group on the owning worker. The backward pass propagates derivatives through all recurrent caches, convolution tails and archive state. Each boundary label is predicted exactly once from its preceding input. Diffusion draws use absolute anchor identities. The frozen teacher and validation stream through the same boundaries. Workers align forward and backward counts with masked padding. The extra forward passes and host transfers count toward measured wall time.

Retrieval trials place the eighth query token on the final anchor before the answer. The nominal test length is the cap. For stride K the prompt has `length - K + 1` tokens. Trials record the zero-based query end, read anchor and stride. Gate replay requires the archive read to include the complete query at the deployed stride. Controls preserve this alignment.

Gate evaluation checks every eligible text logit before selecting a token. Deliberately masked vocabulary rows are excluded. Reports store trial IDs, ranked page IDs, targets, predictions and predictions after removing evidence. Replay verifies the 40 unique trials and recomputes page hits and exact matches. Capacity and outcome flags must be JSON booleans.

## Locked comparison

Install the optional `panel` extra on the evaluation host. Use pinned local snapshots and benchmark exports. The `panel` suite accepts `--track base|post --cases PANEL.json --batch 1|8`. For the Qwen counterpart use `reference` with the same cases, track and batch, plus `--snapshot LOCAL_DIRECTORY --revision REV --out FILE`. The reference loader uses local files only. Use a distinct, audited post-trained checkpoint for post comparisons.

Panel JSON contains an `items` JSONL path, its `sha256`, suite `revisions`, per-suite output `limits`, an EOS ID in `eos`, a pinned `math_verify` package version, `timeout` and a digest-pinned local Docker `runner` for HumanEval+. All rows include unique id, suite and fully rendered prompt. For `mmlu-pro` and `ceval`, supply single-token labels, the correct answer label and limit one. For `math-500`, supply the reference answer. For `humaneval+`, the isolated image must own the pinned tests, accept a JSON object with task_id and completion on stdin, and emit a JSON boolean in the passed field. No generated code runs on the host. Prepare the runner independently and review isolation before enabling code evaluation.

Before scoring, add a `references` object to the trusted panel JSON. Include an entry for each evaluated track. Use `base` with model `Qwen/Qwen3.5-35B-A3B-Base` or `post` with model `Qwen/Qwen3.5-35B-A3B`. Each entry contains `model`, `revision` (the immutable 40- or 64-digit lowercase hexadecimal commit) and `checkpoint` (the local snapshot digest). Verify the source revision independently before pinning. Compute the digest offline with the following command.

```bash
python -c 'from pathlib import Path; import sys; from laland.hl_reference import snapshot_digest; print(snapshot_digest(Path(sys.argv[1])))' "$SNAPSHOT"
```

The reference evaluator checks the requested revision and the hashes of the weights, weight indexes, tokenizer, model config and generation config when present. Both candidate and reference reports bind the locked panel, track, reference pins and the full set of domain and item IDs. The report checker validates every cell against this selection. Keep the trusted manifest and raw results with the experiment.

Generation, choice scoring, retrieval and timed decoding reject nonfinite scores in the assigned text vocabulary before selecting a token. Reserved padding rows remain excluded. If this check fails, diagnose the model and precision settings before repeating the evaluation. Discard the incomplete measurement.

Pass the same `--track` to both `panel` and `cost`. This trainer records `run.track` as `base`. A post comparison requires independently post-trained pairs whose verified checkpoint manifests contain `run.track` set to `post` and a `run.post_training` object. Its `base_checkpoint`, `data` and `protocol` fields are SHA-256 digests of the original pair manifest, supervised data manifest and post-training protocol. Its `tokens` field is a positive integer. The two arms must have distinct original checkpoints and share the supervised data and protocol. The evaluator checks the manifest identity against the report. It does not perform post-training.

Run the `cost` suite for the candidate and matched L-only control A at both batches. Use the same L architecture, tokenizer, source, dataset, context, seed, foundation, branch point, horizon, step and precision. Use a distinct trained control checkpoint with history and velocity disabled. The larger causal control F is a separate experiment and cannot set the serving threshold.

The comparison index contains four two-file arrays named `panel`, `reference`, `cost` and `low`. Each contains batch 1 and 8 reports. The decision requires a positive lower paired 95% bound, no domain more than two points behind, competitive p95 latency and GPU-seconds per correct answer, and fixed-length GPU time within 1.30 times L. Keep raw predictions, timings, failed items, optional NVML energy, scorer versions, decision and excluded items. No quality or serving-cost result is implied by the shape audit.
