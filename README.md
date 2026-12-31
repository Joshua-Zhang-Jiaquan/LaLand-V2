# LaLand-V2

[**Current round**](results/icml2027/cycle-four/README.md) · [10B training schedule](experiments/icml2027/cycle_four/README.md)

[**Round four results**](experiments/icml2027/cycle_four_findings/README.md) · [Stage decisions](experiments/icml2027/gate_margins/DECISIONS.md) · [Training credit and spend](experiments/icml2027/stage_account/TABLES.md) · [December 31 log](results/icml2027/DAY-2026-12-31.md)

The flat two-query reader leads on ordinary development text at step 10,496. The hierarchical reader handles more revised facts in a separate 65K diagnostic. We are measuring whether additional history actually helps language prediction at fixed cost.

[**Cycle three 200M results**](results/icml2027/cycle-three/README.md#four-extensions-at-2048-updates) · [H/L and diffusion controls](results/icml2027/cycle-two/README.md) · [Qwen3.5-4B comparison](experiments/icml2027/qwen4b/README.md)

In cycle three, at 1.074B training positions the aligned single reader led on development text loss. Repeated reading gave no additional net recoveries. The 1B transfer remains on hold.

[**Iterative reader v1**](experiments/icml2027/iterative/README.md) · [Cycle one results](results/icml2027/iterative/README.md) · [Finalist measurements](results/icml2027/finalists/README.md) · [Earlier 9B protocol](experiments/icml2027/iterative/COMPARISON.md)

[Long-term goal and evidence gates](LONG_GOAL.md) · [**Historical 38 screens**](results/icml2027/LATEST.md) · [ICML 2027 protocol](PLAN.md) · [Research log](results/icml2027/STATUS.md) · [Team responsibilities](AGENTS.md)

[**H/L 200M masked-block training**](experiments/hl-block200/README.md) · [16K attention screen and gated 10B curriculum](results/hl-block200/README.md)

[**Next stage · 524,288-token context**](results/hl-nex-context/PLAN-512K.md) · Development diagnostics, linked training and promotion rules.

[**Round 2 on eight H100s**](results/hl-nex-context/ROUND2.md) · The 256-document evaluation is complete. Both models gained slightly from 16K context. Neither recovered a complete four-token answer. All four matched 4K runs completed step 1,250.

[**Language modeling and 16K diagnostics**](results/hl-nex-context/README.md) · [Next experiment plan](results/hl-nex-context/PLAN.md). Both frozen models ran at 16K. One QA document drove most of the observed loss reduction. H/L retrieved none of the requested pages in the small bilingual check.

[**Final Nex-N3 pilot decision**](results/hl-nex-milestone/FINAL.md) · [Paired training log](results/hl-nex-milestone/ENDPOINT.md) · [Step 2,000 decision](results/hl-nex-milestone/DECISION.md) · [Feedback diagnostics](results/hl-nex-milestone/FEEDBACK.md) · [FP8 and recovery](results/hl-nex-milestone/RUN.md)

Both BF16 arms finished 3,815 updates and 2.00B input positions. L-only scored 3.224090 macro development CE and iterative H/L scored 3.224376. The paired 95% interval for their difference includes zero. H/L used 42.0% more training H100-hours after step 954. Keep L-only as the baseline and hold scaling. [Pilot review](results/hl-nex-milestone/README.md) · [Earlier checkpoint sweep](results/hl-nex-checkpoint-eval/README.md)

[**Nex-N3 pilot results on 8 H100s**](results/hl-nex-pilot/README.md) include the training curves, per-step metrics, memory benchmarks and checkpoint recovery history. See the [recovery and H-gradient audit](results/hl-nex-pilot/REVIEW.md) and [exact pilot trainer](experiments/hl-nex-pilot/README.md). [Read the response on H collapse and scaling](results/hl-nex-pilot/RESPONSE.md) or [follow the control experiments](results/hl-nex-controls/README.md).

**H/L Revision 1** has a [separate setup and verification guide](HL.md), uint32 data format, paired checkpoints and opt-in launcher. The sections below describe original V2.

A PyTorch research implementation of the [LaLanD-Muir v2 design and Nex-N3 curriculum](https://chatgpt.com/share/6b29069b-c560-83ee-b16a-599a4c00fff1). The [original runbook configuration](laland/recipe.json) defines the 998,871,202-parameter model and 29,999,759,360 student input positions. The repository includes no pretrained weights or Nex-N3 records.

For the full schedule, follow the [cluster preparation and launch guide](TRAINING.md). Installation does not start training. CUDA throughput, full-corpus packing and long-context quality require validation on the target devices.

## Try the entire pipeline offline

Use Python 3.11+ with a PyTorch build for your hardware. The `hub` extra installs Parquet and Hugging Face support. From the checkout root, use fresh output directories for each run.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hub,test]'
python -m pytest -q
python -m laland.fixture --out runs/demo-data
python -m laland.train --size tiny --data runs/demo-data --out runs/demo --verify-data
python -m laland.evaluate --data runs/demo-data --checkpoint runs/demo/step-00006.pt \
  --out runs/demo/eval.json --length 1024 --trials 20 --batch 1 8
```

This generates artificial bilingual records, trains a 512-ID tokenizer, takes six optimizer steps across A–E, and evaluates the saved checkpoint. Both branches of B execute. The fixture creates all eleven source schemas and uses English and Chinese web examples for its short training schedule. Its metrics only test execution. The trainer rejects fixture data for the pilot and 1B presets.

```sh
python -m laland.audit
python -m laland.audit --smoke 1b
python -m laland.audit --capacity
```

The first command counts model tensors on the meta device. The second runs a short random-input BF16 forward and backward pass with real weights and requires several GB of memory. The capacity check uses reduced widths and the full archive sizes. It streams 1,048,576 tokens through the network and tests FIFO eviction after another 640 tokens. Retrieval quality needs separate evaluation.

## Architecture

| Module | Implementation | Parameters |
|---|---|---:|
| Tied 65,536-token embedding and causal backbone | 32 × 1,536 with 12 heads of width 128 and GELU width 5,120 | 957,286,272 |
| Frozen PCA probes | Eight heads of layer 27, 24 probe columns | 286,720 |
| Compressed history | One routing query, eight read queries, tied value codec | 917,504 |
| Continuous denoiser | Four alternating forward/reverse Muir layers, width 512 | 17,711,632 |
| Parallel decoder | Three causal Muir layers, width 768, tied bridge | 22,669,074 |

[Static-gain Muir](https://arxiv.org/html/2611.08376v1) uses asymmetric erase and write gates. [The scan](laland/muir.py) solves a chunk-local triangular system for the rank-one residuals with FP32 log decays and state matrices. The scalar-token path provides a reference for testing both outputs and gradients. The chunk size is 256. The implementation uses native PyTorch operations and activation checkpointing.

[History](laland/memory.py) pools one summary per 16 committed tokens. When 40 records accumulate, the oldest eight become a page with four pairs of compressed keys and value codes. Up to eight of 8,192 pages join the 32–39 recent summaries after warmup. The router breaks ties by recency. Only compressed records and vocabulary outputs use softmax. The runbook's 32.88 MiB per stream is a logical BF16 cache budget. Working tensors, allocator overhead, gradients, model weights and host-side bookkeeping are extra.

[Generation](laland/model.py) forms a normalized 256 × 32 dictionary once per block. The regularized triangular solve gives a stopped projection basis for the clean teacher targets and the reverse read map. Only the 16 × 32 predictive coordinates receive noise. The four DDIM evaluations reuse the dictionary and reset their temporary states. The decoder predicts all 16 positions in one pass. Generation commits exactly the returned tokens, including a terminal EOS if emitted.

## Prepare Nex-N3

The [Nex-N3 dataset card](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData) describes access requirements and upstream terms. Use an approved Hugging Face login. The default revision is `752b566eeaf60d94b133d604c6619d28f1e7cb1d`. The loader excludes repository metadata. Inspect actual payloads before committing to a large build.

```sh
python -m laland.data --inspect --limit 10000 --out runs/inspection
python -m laland.prepare --local /path/to/nex/data --out runs/n3 \
  --exclude /path/to/evaluation-texts.txt
python -m laland.audit --data runs/n3 --pack-all
python -m laland.schedule --inventory runs/n3/inventory.csv --out runs/planned
```

Use `laland.prepare` for quota-driven production runs. The following input options refer to the lower-level `laland.data` inspection and sample builder. The inspection emits column, type, role, script and quarantine counts per configuration. Local input accepts `<config>/*.parquet` or `<config>.jsonl` exports. Set `--revision` to the actual export commit. Omitting `--local` fetches the pinned Hub shards. `--limit` bounds raw records per source. Bounded Hub reads use Parquet range requests. Each touched row group can still transfer tens of MB. Use `--stream` for range reads on an unrestricted build, which otherwise caches complete shards. Plan storage for cached shards, SQLite staging, indices, token arrays, and checkpoints. The default unrestricted build visits the entire release's eleven content configurations.

- Web and math accept `text` or `content`. QA accepts native `messages`, explicit question/answer or prompt/response fields, completely delimited ChatML, or a single line-delimited `Question:/Answer:` or `input:/output:` pair. User, system, tool and control positions are masked. Reasoning and answers are supervised. Unrecognized boundaries are quarantined. Check `schema.json` and adapt [the serializers](laland/data.py) to any unseen gated fields.
- Provide held-out evaluation texts and question stems one per line for exclusion. Normalized hashes, URL or question/problem family IDs and a shingle similarity filter remove duplicates before the deterministic 99.8/0.1/0.1 split. Near-copy detection is heuristic. Review cross-source matches and exclusions on the actual sample.
- Byte-level BPE fits a stratified train-only sample targeting 2 GiB. The store contains uint16 IDs, bit-packed masks, family and source provenance, token counts, length profiles, a tokenizer digest and file checksums. The manifest records actual BPE sample bytes by source, round-trip checks and token, byte, Han and formula counts from up to 128 records per source and split. Keep the staged raw data and outputs private. Use `--verify-data` when training to rehash the entire store.
- [Packing](laland/packing.py) samples without replacement by remaining source debt. Independent examples start fresh streams. Fragments can split natural text at token boundaries to fill a window. Oversized QA waits for longer windows. Linked streams carry state through support, distractors and delayed questions. The four constructors target 40% cloze, 25% related passages, 20% delayed math and 15% changed values by linked position count. Delayed questions use verified operand bindings, shared-unit counts or exact integer equations in the original worked solution. Every distinct premise quantity in a worked derivation must contribute to the final answer. Changed-value tasks can use a repeated numeric field within one passage or two matching passages. The final context must contain exactly two matching keys, different displayed values and at least three source records. Unsupported constructions use a same-budget span fallback. For rare tasks the sampler looks up to 128 QA or 256 web records ahead per source. It saves claimed indices in the checkpoint and skips those records when the regular cursor reaches them. The sampler checks completed exact-copy windows for additional answer occurrences, including across document joins. It retries without consuming quota on rejected attempts. Each complete schedule, including each fallback, must retain [at least 90% of the positions requested for each task](TRAINING.md#minimum-curriculum-coverage) and account for every substitution. Review realized task counts and evidence spans before scaling. Semantic validity and usable source volumes require a corpus pilot.
- All serialized positions count, including controls, masked prompts and repeated spans. Each stage checks source totals within 0.1% while enforcing the exact input budget. A whole-response fit or inventory shortfall can stop packing. The online ledger records each example's source intervals and answer-to-evidence offsets separately from the model input.

## Validate a bounded Nex-N3 sample

Use a private storage location for all data, checkpoints and logs. Run `hf auth login` in a trusted terminal or supply `HF_TOKEN` through your job environment. The example below limits raw records, the BPE sample and the optimization budget independently.

```sh
umask 077
python -m laland.data --limit 512 --web-limit 10000 --sample-mib 32 --out runs/sample-n3
python -m laland.audit --data runs/sample-n3 --smoke tiny --out runs/sample-packing.json
python -m laland.train --sanity --size tiny --data runs/sample-n3 --out runs/sanity --verify-data
python -m laland.evaluate --data runs/sample-n3 --checkpoint runs/sanity/step-00006.pt \
  --length 16384 --trials 20 --out runs/sanity/eval.json
```

`--sanity` trains on a 75/25 EN/ZH web mix with the real 65,536-ID vocabulary. The six updates include 4K foundation and teacher transitions, then 16K linked streams with 2K truncation. Calibration uses four short training examples. Select `--size pilot` or `--size 1b` and `--until 1` for a larger foundation check. The sanity schedule, shortened calibration and sample tokenizer are for engineering checks only. A small sample may lack usable held-out examples. Increase web coverage in that case. Use a fresh corpus and output directory for production.

The packing audit independently constructs one complete maximal-length global batch per stage at the requested cap. Review `missing_sources`, active labels, task counts and realized source shares. `linked_shortfalls` reports positions reassigned to span tasks when a requested construction was unavailable. Adding `--smoke tiny` performs one separate optimizer update on one example per source, preserving whole QA records and taking up to 256 positions from web and math. These probes can reuse data across stages. `python -m laland.audit --data runs/n3 --pack-all` instead replays all 45,805 updates in order without a model. At the default cap it also replays all three fallback schedules from the last shared sampler state. This checks feasibility, whole-response constraints and stage quotas and can take substantial time. Run it on the prepared full corpus before scheduling accelerator time.

## Train and resume

`python -m laland.schedule --out runs/planned` emits the exact source quotas, window totals and update CSV. `--cap` accepts 65536, 131072, 524288 or 1048576. The planned schedule contains 3,256,877,056 linked positions and 244 million-token streams.

| Stage | Steps, inclusive | Main behavior |
|---|---|---|
| A | 1–36,000 | Causal CE at 4K, freeze foundation teacher, fit PCA and RMS scale |
| B | 36,001–42,000 | First 500 updates freeze the backbone and reuse clean reads, then use the separate teacher through layer 27 |
| C | 42,001–45,000 | Delayed evidence and competing keys through 64K |
| D | 45,001–45,500 | Gated extension to 512K with shorter replay |
| E | 45,501–45,805 | Gated 1M adaptation with shorter replay |

The 191,395,720-parameter `pilot` retains the main schedule and vocabulary. Production launches, including any `--until` stop, require the complete post-filter inventory, sufficient intact QA by context length and at least 20 EN and ZH records in each held-out split. Inspect 10,000 rows per source across multiple shards, fit on the full stratified 2 GiB budget and supply benchmark exclusions before launch. Use `bash scripts/30b.sh hardware` to check native BF16 and worker communication with no model or optimizer. The [cluster guide](TRAINING.md) covers the full packing report and separate four-update hardware probe, including build, device and final checkpoint validation. Set the actual environment paths and worker count before using this example.

```sh
bash scripts/30b.sh check
UNTIL=45000 bash scripts/30b.sh train
```

Before model allocation, all workers compare the launch phase, corpus digest, model settings, context cap, stop step, output path and resume checkpoint digest. A mismatch stops the launch on all ranks. The trainer uses two AdamW learning-rate groups, warmup and cosine decay, global norm clipping, FP32 master weights and BF16 autocast on CUDA. CPU defaults to FP32 and accepts `--bf16`. Examples are split across data-parallel workers. Loss sums share global active counts before gradient reduction. Long examples carry detached state every 16,384 positions, shortening a segment when necessary to preserve a paired block. Remote positives and a hard negative can replay their source page for gradients. When long streams are fewer than workers and divide the world size, adjacent ranks share each stream. Forward segments run in order and transfer detached recurrent, teacher and history state. Ranks backpropagate concurrently after each group of segments. For example, eight workers on two million-token streams form two groups of four. Use `--data-parallel-only` to disable this behavior. State transfers and sequential forwards can dominate the native PyTorch implementation. There is no fused accelerator kernel. Profile memory and throughput on the target hardware before issuing a large run.

[The joint objective](laland/objective.py) adds causal CE, paired block CE, 0.1 times velocity MSE and 0.1 times routing NLL. The frozen part of B omits causal CE. Auxiliary strides are 4/8/16/16 in B/C/D/E and delayed-answer starts are always eligible. Decoder training draws 50% projected teacher, 40% detached paired low-noise estimates and 10% missing plans. Inference starts from noise.

Snapshots are atomic at complete updates and include optimizer, step, model, frozen teacher, bases, scale, corpus identity, sampler cursors, pending records and source counters. A run registry keeps every stage end and the two newest periodic files. `--keep N` changes the periodic count. Keep space for one additional temporary snapshot. The trainer refuses to overwrite snapshots from another run. Resume the latest file or choose a fresh output directory to branch. Sampling noise is seeded per update, stream and segment. Use the same world size and precision for reproducible restarts. `--resume` accepts a step file. `train.jsonl`, `ledger/` and `realized.csv` hold metrics and accounting, including context group size, positions per second and maximum peak allocation across CUDA workers when available. Reconcile completed runs with `python -m laland.schedule --realized runs/full/realized.csv --out runs/reconciled`.

## Evaluate and gate context extension

```sh
python -m laland.evaluate --data runs/n3 --checkpoint runs/full/step-45000.pt \
  --reference runs/full/step-42000.pt --length 131072 --out runs/full/gate-131072.json
RESUME=runs/full/step-45000.pt UNTIL=45500 bash scripts/30b.sh train
python -m laland.evaluate --data runs/n3 --checkpoint runs/full/step-45500.pt \
  --reference runs/full/step-42000.pt --length 524288 --million-dry-run \
  --out runs/full/gate-524288.json
RESUME=runs/full/step-45500.pt UNTIL=45805 bash scripts/30b.sh train
```

The gate checks run, size, variant, manifest and SHA-256 digests of both the candidate and its B reference. It recomputes the decision from 20 held-out single-key trials across ten depths in each language with the default evaluation settings. Keep the original files and evaluate with the defaults above. The extension checks require finite state, at least 70% single-evidence page recall, a ten-point accuracy drop when evidence is removed, and at most 2% relative short NLL regression per language versus B. The second check also tests capacity at 1M. On failure resume C with `--cap 65536` for both remaining stages, or resume D with `--cap 524288` to replace 1M updates by 128K. Keep the same corpus and use the corresponding branch of the full packing report on resume.

Use `--split test` for final held-out results. Sweep `--length` over 4096 through 1048576, `--keys` for evidence load, and `--steps` over 1, 2, 4 and 8. The evaluation reports per-language causal NLL, paired and sampled diagnostics, exact copy accuracy across ten depths, support coverage, removal, recent-only, donor-swap, altered-value, query-only and oracle controls. The evaluator checks unique answers after inserting evidence and breaks results down by language. Diagnostics use one paired example per language. The timing probe includes prefill in TTFT and commits in throughput, reporting batch 1 and 8 by default. Repeat measurements before making performance claims.

Each `--length` evaluation also reports `order_controls` globally, per language and per trial. Two different four-token values drawn from a held-out passage are displayed under one eight-token key. A distinct passage supplies a second key and a fixed value. Both branches use identical distractors, queries and sampling noise. Only the two values of the first key trade places. `both_latest_exact` requires both last-displayed answers to be correct. `both_unrelated_exact` requires the other answer to remain correct. `joint_exact` requires all four predictions to match. These constructed tests measure sensitivity to display order. They make no claim about real-world chronology and do not change the promotion thresholds.

`--cases path.jsonl` accepts local benchmark exports with a `suite` field. [Adapters](laland/benchmarks.py) cover HellaSwag, ARC, MMLU, C-Eval, GSM8K, MATH, CMATH, RULER, BABILong and NoLiMa. Normalized examples can use these forms.

```jsonl
{"suite":"choice","prompt":"Which is larger?","choices":[" two"," five"],"answer":1}
{"suite":"copy","prompt":"Repeat the word lake.","answer":["lake"],"max_tokens":8}
```

Choices use length-normalized block log scores with a shared first sampled plan. Generation supports exact match, all-target coverage, last-number extraction and boxed-string comparison. These local metrics do not establish official leaderboard results or symbolic equivalence.

For controlled comparisons train separate output directories with `--variant baseline`, `sparse`, `iterative`, `mlp`, `no_history` or `full`. The causal baseline updates its backbone throughout B using a continuous cosine schedule and disables the auxiliary heads and teacher. This keeps its optimizer update count matched. The deterministic iterative control shares the full model's architecture and uses four zero-initialized residual refinement calls by default. Use a common context cap for comparisons, especially controls without historical retrieval. Report actual compute and repeat across seeds before attributing differences to diffusion.
