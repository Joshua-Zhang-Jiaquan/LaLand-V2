# Fourth development layout

Use the pilot development panel only. The 16,384-token windows advance 768 positions, placing the 256 new targets at positions 16,896 through 17,151 inclusive in the original documents. The pilot array stops at 16,895. The [supplement](supplement.py) verifies the private development index, all original full-document hashes and every stored prefix before collecting the extra block. It reads only the declared byte ranges. One sentinel block marks each document too short to extend. No sentinel enters the evaluation.

With the usual training imports available, stage once on private storage. Rerunning the command verifies an existing supplement and refuses changed bytes.

```sh
python -B -m cycle_four.supplement --pilot "$PILOT"
```

## Language and retrieval

The original 256 documents are shared context. Exclude every 256-token continuation that repeats any contiguous 256-token window inside the previous 768 targets, plus repeats within the new panel. Exclude special tokens lacking ordinary byte lengths. Take the first 59 eligible continuations per domain in the frozen interleaved order. Use each identical suffix for both 4K and 16K scoring.

| Domain | Too short | Special | Duplicate | Removed for balance | Scored |
|---|---:|---:|---:|---:|---:|
| English | 1 | 0 | 0 | 4 | 59 |
| Chinese | 2 | 0 | 0 | 3 | 59 |
| Math | 1 | 0 | 0 | 4 | 59 |
| QA | 1 | 1 | 3 | 0 | 59 |

The 40 primary retrieval cases use new bindings and generation seeds with two distinct placements per depth decile per language. Reuse the original intact, removed, updated and unrelated conditions. Source documents may overlap earlier development runs and the separate linked diagnostic. Never pool these as independent replication.

Pin `layout.commitment(root, retrieve)` independently for both settings. On readback require equality to `layout.cases(report)` and verify the aggregates with `layout.summary(report)`. Keep all case records private. The [stage adapter](long_eval.py) uses this fresh inventory through step 8,834 including the adjustment update. It checks the 16K transition against the fresh step-128 report. At the same 8,834 checkpoint it separately scores and pins the original development panel. Subsequent gates compare that original-panel anchor and all prior long-stage reports, preserving the 131K checks.

## Optional conflict diagnostic

Do not run [this diagnostic](conflict.py) in the regular training loop. Pin `expected = conflict.commitment(root)` before measurement. On a separately approved evaluation run, gather `conflict.evaluate(model, root, rank, world)` results and call `conflict.aggregate(parts, expected=expected)`. The 40 trials move the replacement value and unrelated control thousands of positions away. The unrelated key is more recent on half the trials. Report initial exact, removed, latest, stale, unrelated, joint revision and preservation, and revision conditional on initial success. Conditioning uses the same trial under two inputs. No result from this diagnostic can change the primary promotion gate.
