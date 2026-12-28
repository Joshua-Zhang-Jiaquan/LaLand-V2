# Round 2 · frozen evaluation and matched 4K training

[Submission record](../../../results/hl-nex-context/ROUND2.md) · [Original plan](../../../results/hl-nex-context/PLAN.md) · [Reconstruct the frozen trainer](../README.md)

The first allocation uses eight H100s sequentially across four arms. It scores both step-3,815 models on the new development panel before any fresh training. The 16K linked training stage requires a separate release.

## Private inputs

Work from a private experiment root with the implementation copied into `src/`. The parent directory contains the reconstructed pilot under `hl-cache-fe920d6/source`, its [import helper](../import1250.py) and immutable packed store under `hl-cache-fe920d6`, the original pilot data under `hl-pilot-fe920d6/raw`, offline Python wheels under `runtime/wheels`, and [the verified endpoints](../../../results/hl-nex-milestone/audit3815.json) under `hl-milestone-2000`. The A05 foundation at step 954, all rank payloads, original tokenizer and staged Nex index are required. The publishing tree intentionally excludes data, private identifiers, job requests and weights.

With the reconstructed source and pilot helper on the Python path, run in a new workspace.

```bash
python src/panel.py ../hl-pilot-fe920d6/raw ../hl-cache-fe920d6/store panel
python src/preflight.py
python src/round.py > round.json
pin=$(sha256sum panel/release.json | cut -d' ' -f1)
# Run the next line only inside the intended eight-H100 allocation
bash src/launch.sh a01 "$pin"
```

[panel.py](panel.py) verifies the original manifest, ledger, staged index, tokenizer and exclusions. It removes every pilot and previously excluded shard from consideration. It selects one document per new shard using seed 3815, rejects reserved split hash buckets, repeated document IDs, full-content hashes, group matches, normalized prefix duplicates and known benchmark matches. Treat these new records as development only and exclude their shards and identities from all future training releases. Only the private manifest contains those paths and document hashes. This screen cannot rule out every semantic near-duplicate.

[evaluate.py](evaluate.py) splits 64 documents in each domain across eight devices. Each window length ends at token 16,384. The final 256 labels are identical. The H/L model is also scored with archive reads off at 16K. For retrieval, choose the first 20 eligible documents per language with unambiguous keys and repeat those trials at 4K and 16K. Each trial has six conditions covering inserted evidence, removal and both update orders for the original and unrelated queries. Query alignment uses the final stride-eight anchor. Keep per-document output private. This is a development diagnostic and cannot unlock the formal 128K release.

[foundation.py](foundation.py) imports the step-954 DDP foundation using identical payloads and the ordinary 8 × 2 execution path. [gradient.py](gradient.py) checks the first update against the previous layout. [launch.sh](launch.sh) qualifies A and C first, then trains A and C, then qualifies and trains B and D. Each arm restarts from the shared foundation for the counted training run. Qualification steps are separate. [verify.py](verify.py) checks schedule and memory bounds, compares step-level exposure to A and verifies each final checkpoint, including optimizer files. An error stops the launcher. The submitted scheduler limit is 48 hours.
