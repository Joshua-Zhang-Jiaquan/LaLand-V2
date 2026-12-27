# Frozen pilot context diagnostics

[Results](../../../results/hl-nex-context/README.md) · [Proposed next round](../../../results/hl-nex-context/PLAN.md)

Use the [reconstructed pilot source](../README.md), the original private store and raw shard directory, and the two native step-3,815 checkpoints. Run from the repository root with the reconstructed source first on the Python path. The public [audit](../../../results/hl-nex-milestone/audit3815.json) pins both manifest digests. The probes verify each model, store identity, ledger, raw manifest and selected token payloads. They query only development documents. They write aggregates without token IDs, document identifiers or model weights.

```bash
set -eu
export PYTHONPATH="$PILOT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tool=experiments/hl-nex-pilot/context
audit=results/hl-nex-milestone/audit3815.json
python -m pytest -q "$tool/test_context.py"
python "$tool/round.py" > round.json
args=("$STORE" "$RAW" "$audit" "$HL_CHECKPOINT" "$LOW_CHECKPOINT")
MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 python "$tool/probe.py" "${args[@]}" results.json
python "$tool/recall.py" "${args[@]}" recall.json
```

- [probe.py](probe.py) selects the shortest eligible unmasked development document per domain, breaking ties by content digest. Eligible documents occur in the packing ledger, have no exclusion reason and contain at least 16,384 tokens. The probe reconstructs the first 16,384 consecutive tokens of each document and also takes the last 4,096 and 512 tokens of that same span. All lengths end on the same token. It carries recurrent state between 512-token chunks and starts each condition afresh. It scores zero-based positions 16,128 through 16,383 from their preceding hidden states over the assigned text vocabulary. All 256 targets are teacher-forced. The first prediction therefore has 16,128, 3,840 or 256 preceding tokens, respectively. The no-history condition disables archive reads while keeping H's recurrent path and L active.
- [recall.py](recall.py) uses the English and Chinese documents from this panel. Starting at position 16,384, it takes the first eight nonoverlapping eight-token keys and four-token continuations satisfying uniqueness and absence checks. It inserts them at the start of zero-based pages 2, 6, 10, 14, 18, 22, 26 and 30, each 128 tokens wide. Removing evidence restores the original text. The same evidence is queried at 4K and 16K. At each nominal length, the final query token is on the anchor at length minus eight. An independent copy of the prefix state receives each query. The 16K prefix contains no earlier query or generated answer. Exact match requires all four greedy tokens. A hit means the right page is among the four selected at the query anchor. In the removed condition, hits refer to the same page numbers in the unmodified text.
- The eight questions per language share one prefix. This is a repeated-key diagnostic with multiple pieces of evidence per document. It differs from the independent 40-trial [promotion suite](../../../HL.md#evaluation-and-context-promotion). It cannot authorize a context extension.
- [test_context.py](test_context.py) checks suffix alignment against a direct forward pass, batched retrieval against independent decoding, prefix immutability and training budget arithmetic. [round.py](round.py) validates proposed flag combinations and computes task demand without opening a corpus, reserving GPUs or launching training. It does not qualify any hardware or store.

To reproduce the chart with Matplotlib 3.9.2, run `python experiments/hl-nex-pilot/context/plot.py results/hl-nex-context` from the repository root.
