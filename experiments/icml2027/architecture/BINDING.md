# What the copy head learned

## Narrow training audit

The [aggregate training audit](evidence/linked_training.json) covers three checksum-pinned 16K bundles used for training, the screen and continuation parts 00129 and 04609. It reads their training annotations and tokens only. It excludes all development, confirmation, benchmark and test data. There are 3,072 linked rows and 49,152 queries.

| Training task | Queries | All reply IDs on the intended pages | Contiguous reply on final page | Four distinct reply tokens |
|---|---:|---:|---:|---:|
| Span | 19,744 | 19,744 | 19,744 | 18,970 |
| Related | 12,256 | 12,256 | 12,256 | 11,745 |
| Update | 7,344 | 7,344 | 7,344 | 7,068 |
| Arithmetic | 9,808 | 898 | 0 | 2,794 |

All sampled span keys used the eight tokens ending immediately before a fresh answer block. Every span reply appeared in the same four source slots. None repeated one token four times. The update audit considers only the current record. Arithmetic still needs generation or computation even when both operands are found. The repeated layout also means that learning where the reply usually sits can succeed without learning a general addressing rule.

A separate lexical diagnostic used only the first span query per row, 1,234 in total. It counted distinct visible terminal tokens shared with each historical page, giving fractional credit under uniform cutoff ties. Expected top-two page coverage was 32.64% using the final token alone, 89.96% using the full preceding page and 99.34% using the known last eight key tokens. The last case uses knowledge of the data format. This is a diagnostic exhaustive scan. It neither measures nor modifies the learned router. On average 92.66 historical pages contained the final query token.

The learned router sees the previous encoded endpoint plus the shared linear plan, so it can in principle represent more than a single token. However, pooling a long page or region can dilute short key matches. Updates give the same key twice, while a related lookup can require an alias absent from the prompt. These are separate failure modes to test.

## Synthetic four-token probe

The [measurement file](evidence/distinct_probe.json) records a single tiny copy-enabled model with seed 740 and 52,961 parameters. Each of 400 updates consumed eight newly sampled 512-token streams, totaling 1,638,400 positions. Each key had eight distinct IDs. Each reply had four distinct IDs drawn from 16 choices. Fresh contexts contained several distractor bindings and four queries. The key, reply and filler alphabets were disjoint. This intentionally simplified exercise tests binding mechanics. It does not establish realistic corpus performance.

The answer block was wholly hidden for training. The direct evidence loss had weight 0.25 relative to the answer mean. Only training used supervision. For each snapshot, generation consumed the first 480 clean tokens from the same set of 128 separately generated streams, with no future target revealed. The live route received no annotations. Forced reads replace only the two page IDs, holding the companion constant when swapping rank. The disabled head reuses the same trained weights. These are interventions on one checkpoint, without additional training arms.

| Update | Evidence first | Evidence second | Live exact | Forced first exact | Forced second exact | Head-off exact |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 5 | 0 | 0 | 0 | 0 |
| 100 | 21 | 12 | 9 | 37 | 1 | 0 |
| 200 | 42 | 28 | 34 | 101 | 0 | 0 |
| 400 | 84 | 31 | 84 | 128 | 1 | 0 |

The final live route found the page in 115 of 128 cases. It recovered the four-token reply in 84 cases. Forcing the correct page first achieved 128/128, while reversing the same two pages produced 1/128. All 31 cases with the correct page already ranked second failed live. Forced first with the copy head disabled, deliberately incorrect pages and shuffled values each produced 0/128. The result identifies a strong rank preference in this setup. The first and second source positions have independent learned offsets, and the first page is usually correct more often during training. Tie source offsets across ranks or randomize selected-page order during training to test whether content matching improves. Keep rank-sensitive reporting even if the overall page hit rate improves.

## Reproduction

Use the [architecture environment](README.md) and a private training-only mount. The synthetic command uses no mount.

```bash
python experiments/icml2027/architecture/tests/linked_audit.py --training-root "$TRAINING_ROOT" > linked_training.json
python experiments/icml2027/architecture/tests/distinct_probe.py --out distinct_probe.json
python -m pytest -q experiments/icml2027/architecture/tests/test_binding.py
```
