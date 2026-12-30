# Which readers can reach the evidence region?

Three controls cannot meet the existing **14 of 20 per language** region threshold at the first 16,384-position stage. The [calculation](result.json) follows the native shortlist for the original, intact binding. It is a limit on routing credit. A trained model can still use its accumulated state or other information to answer.

| Screen | Available historical pages at prediction | Possible regions | Maximum region hits per language |
|---|---|---|---:|
| S15 recent | 1019–1020 | 127 | 0/20 |
| S16 linear | None | None | 0/20 |
| S20 resident | 1006–1020 | 125–127 | 0/20 |

The [probe](../../hl-block200/evaluate.py) commits 1,022 pages before prediction. The newest evidence region is 118. In [routing](../architecture/routing.py), the evicted-background option restricts S20 to its resident candidates even though its configuration names exhaustive retrieval. Region credit uses the original shortlist before any subsequent force override. Decoder layers share the same bank. Training labels can change which legal page wins, but cannot enlarge the region set.

## How to use this result

Keep all three 512-step screens and the [nomination rule](../nomination/README.md) unchanged. The 2,048-step comparison also precedes the [stage gate](../evaluation/development.py). An unchanged recipe on this path would fail the gate at step 8,834 even if its text loss were favorable. The region criterion and the separate net recovery test both apply. Report this constraint when considering further training. A change to the reader or metric would need a distinct prospective comparison.

The [AR controls](../evaluation/controls.py) use a different gate. S34–36 record unavailable region credit and retain the short-loss and net checks. S37 and S38 have an index capable of reaching older pages, so the time-based exclusion above does not apply. This calculation makes no claim about their learned recall.

## Reproduce

The [standard-library checker](certificate.py) pins 20 source files and rejects changes to the audited implementation. From `experiments/icml2027` run the commands below. The tests use synthetic bounds. No training data, model, checkpoint or GPU is required.

```sh
python -B -S -m region_bound.certificate | cmp - region_bound/result.json
python -B -S -m unittest discover -s region_bound/tests -q
```
