# Development probes for distant evidence

[Plan and decision rules](../../../results/hl-nex-context/PLAN-512K.md) · [Step-1,250 parents](../../../results/hl-nex-context/ROUND2.md)

Use the pinned pilot trainer environment and the private directory layout from round 2. Copy this directory as a sibling of `hl-cache-fe920d6`, `runtime` and `hl-round2`. Set `PYTHONPATH` to the frozen pilot source and its parent. The launcher uses the existing offline runtime wheels. No model weights or data ship with this code.

```bash
sha256sum --check eval.sha256
python -m pytest -q src/test_distance.py
python src/panel_check.py ../hl-round2/panel/panel.u32
OMP_NUM_THREADS=1 python src/smoke.py
# Inside a free, approved eight-H100 allocation after A, C, B and D verify
bash src/eval.sh eval01
```

Four independent constructed streams use 32 disjoint documents each. Each has a paired unmodified control. The eight processes score ten forks of the same prefix per stream. The 524,288-position state check uses the unqueried stream. Each fork uses 524,281 prompt tokens and four greedy outputs. The first answer token is scored by negative log likelihood in nats. Five of the ten distances per stream exceed 262,144. The other five form a comparison group that can also contain evicted pages. Never bootstrap these forks as independent documents.

A and B have no explicit archive. For C and D, compare 1,024 and 4,096 pages on the same prompts. Expanded runs also compare a forced single correct page, a forced single distractor page, and disabling the archive at the query. Compare forced correct and wrong first because both replace top-four retrieval with a single read. The absent case forces the page where the evidence would have been. These privileged interventions diagnose the final read only. Earlier recurrent state and archive contents are unchanged. They cannot demonstrate ordinary retrieval.

The launcher verifies model payloads and the panel checksum. It emits private per-rank files and an aggregate `distance-summary.json`. Throughput measures the prefix with state checks, excluding answer decoding and model loading. The reported memory is process peak PyTorch reserved memory. Reject incomplete ranks, nonfinite scores, mismatched manifests and peaks above 70 GiB. The script starts no training and opens no confirmation or test examples.

## Preparing the 16K extension

Use a fresh private directory with the same sibling layout. The sample builder requires the original staged parquet index, its token shards, the pinned tokenizer and exclusions, and the private round-2 development panel. Run from this directory. Use the same software environment as the pilot. The sample cache, raw store, SQLite ledger, imported checkpoints, and rank results stay private.

```bash
umask 077
sha256sum --check training.sha256
python -m pytest -q src/test_curriculum.py src/test_launch.py src/test_weighting.py
python src/sample.py .. selected
python src/curriculum.py ../hl-pilot-fe920d6/raw selected raw
python src/exposure.py
python src/audit.py AC
python src/weighting.py
# After all four 4K runs have verified and the frozen assessment is available
python src/audit.py ACBD
```

The sampler uses the original stage, pilot shard list, exclusions and the dev panel to remove ineligible inputs. A larger candidate limit on the scarce math source preserves the requested mix. The interrupted local sampling pass reused previously checked full-content hashes on replay. This public builder runs the checks from scratch. The raw ledger inventories every member of a packed record privately. Do not move input shards or change the pinned revision during sampling. Shard exclusions and normalized prefix checks reduce leakage risk but cannot identify every semantic duplicate.

The two shorter QA sources provide 400 composite linked windows. The other linked windows are drawn deterministically from the remaining documents. Plain windows use one document. All 16 questions in a linked window score only their answer labels. For span copying and two-hop links, keys and values come from a discarded tail with a deterministic fallback. The latest-value task writes both an old and a new binding. Addition uses two separated operands. These synthetic interventions assess mechanisms and are separate from natural language measures. The source mix is matched on input positions. It differs on active targets, especially for short QA.

The audit invokes the unchanged packer and extension validator. It checks the complete ten-file training parent, schedule, ancestor conflicts, per-source targets, masks, link coverage and member disjointness. An audit of A and C alone cannot unlock the launcher. A new machine requires a compatible hardware import of the foundation and parent, with the original lineage retained. The 16K extension must remain on the original trainer build.

After reviewing the four-arm development results, migration gradient check, storage, wall-time and memory budgets, run one arm at a time in the designated eight-H100 allocation. For example, `bash src/train16.sh A attempt01` uses a fresh output directory. Each invocation runs a separate two-update save/restore probe and 120-update profile and checks the evidence before counted training. It verifies the native checkpoint after each 32-update slice. A failure stops the launcher. Inspect partial outputs and use the trainer's verified resume protocol after a failure. No stage automatically promotes to 64K. The mock launch tests exercise all flags and resume boundaries using the real parser. GPU qualification remains separate.
