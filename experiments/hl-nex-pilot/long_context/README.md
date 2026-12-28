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
