# Replaying ordinary text choices in matched blocks

[Registered comparison](../direct_match/DESIGN.md) · [Original scoring worker](../direct_match/worker.py) · [Decision inventory](inventory.json) · [Resumable repetition](worker.py)

Two clean CPU inventories produced SHA-256 `efaf4aacc27b737b09f4aa1ab3ff8c1cbdc3cb5df30a3cc27bb40b2cf844e1ec`. Each verified the original 512 suffixes, their 4,096 block decisions and the matched lexical and protected parents. There are 256 documents at each length. Many local decisions change within a document. Replicating the full comparison requires 219 matched two-row batches across the two lengths.

| Length | Original switch | Additional local | Additional singleton | Mixed documents | Paired batches | Local bound | Singleton bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | 279 | 10 | 153 | 106 | +0.011846 | +0.000466 |
| 16,384 | 0 | 305 | 5 | 170 | 113 | +0.012904 | +0.000212 |

The last two columns give **upper limits on mean added NLL versus lexical neural** for this particular sample, rounded upward in nats per token. The first term is the observed [joint comparison](../../../results/icml2027/screens/joint-text.json). Only a declined switch can receive an extra lexical mixture. That decision keeps the lexical neural distribution with at least half its original weight on four positions and leaves the other 28 unchanged. The added penalty in exact arithmetic is at most 4 ln(2) per extra block, divided by 65,536 scored positions per length. This bounds only the loss increase. The actual change may have either sign. The bound on the joint term alone would require a different argument because the protected neural route can change all 32 slots.

The inventory estimates no new scores. The complete calculation still replays each mixed document in its original batch. The scoring order of the replication alternates 4K and 16K within each two-document unit. At both lengths it uses the [original per-batch checks](../route_switch/causal.py) on every requested route. All population means and intervals must agree with a fresh execution. The CLI stores private per-block sums in a sealed ledger. It keeps both model inputs and per-document scores out of the public record.

## Measurement owner instructions

Use the same private paths and single-threaded CPU-only environment as the [parent analysis](../direct_match/README.md). Keep `PACKET` outside the repository in an owner-only folder. Use a fresh location. The output directory itself is created at launch.

```bash
set -eu
pin=7df5f016562cac3de65ae8413e2d61b7ae7d698f541695942de833572df6b617
args=(--expected "$pin" --data "$DATA" --selector "$SELECTOR" --gate-a "$FIT_A"
      --gate-b "$FIT_B" --checkpoint "$CHECKPOINT" --native "$TEXT_NATIVE"
      --protected "$TEXT_PROTECTED")
python -m direct_blocks.worker identity
python -m direct_blocks.worker inventory "${args[@]}" --aggregate "$PRIVATE/counts.json"
cmp "$PRIVATE/counts.json" experiments/icml2027/direct_blocks/inventory.json
python -m direct_blocks.worker run "${args[@]}" --out "$PACKET"
```

An interrupted run can resume with `--resume` and the last independently logged progress digest. Each unit binds both document identities, the original outcomes and the verified decisions at both lengths. On completion keep the external completion digest in `SEAL`. To check and compare with the original worker's aggregate run

```bash
python -m direct_blocks.worker review "${args[@]}" --out "$PACKET" \
    --complete "$SEAL" --aggregate "$PRIVATE/repeated-text.json"
cmp "$PRIVATE/text-a.json" "$PRIVATE/repeated-text.json"
```

The review consumes each mixed set exactly once and rechecks all required sums and baseline intervals. The original analysis and replication both use the frozen S17 model in BF16. Four generated tests cover the seal contents, row order, activation bounds and invalid replays.
