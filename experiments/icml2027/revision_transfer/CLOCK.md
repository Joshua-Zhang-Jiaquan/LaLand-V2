# Comparison at a common training cost

[Trainer receipts and paired effects](evidence/trainer-24h.json) · [Equal-token comparison](README.md)

The protected checkpoint for each worker is the first decision at 24 aggregate trainer H100-hours. On eight cards this is approximately three hours on each worker. Validation, loading and waits count on that clock. The subsequent evaluation raises the stored time above the trigger. The original trainer recorded different numbers of updates and training positions across readers.

| Reader | Step | Positions | Saved trainer H100-h | Credited update H100-h | 4K NLL | 16K NLL | Linked latest / 128 | Separate latest / 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | 6,630 | 3,476,029,440 | 24.136 | 22.038 | 4.2042 | 4.2061 | 99 | 17 |
| F2 | 6,563 | 3,440,902,144 | 24.139 | 22.013 | 4.1828 | 4.1869 | 100 | 21 |
| H1 | 6,760 | 3,544,186,880 | 24.070 | 22.079 | 4.4396 | 4.4532 | 121 | 32 |
| H2 | 6,697 | 3,511,156,736 | 24.069 | 22.057 | 4.5275 | 4.5353 | 121 | 31 |

F2 used 35,127,296 fewer training positions than F1. Its 16K loss was 0.01919 nats lower [0.00430, 0.03907]. Its additional gain from extending the prefix from 4K to 16K relative to F1 was −0.00218 [−0.00649, 0.00120]. The hierarchy still resolved more conflicting records, although its language loss was higher. Across 236 fixed documents, F2's own 4K-to-16K gain was −0.00410 [−0.01238, 0.00483]. None of this establishes useful long-context scaling. These are development comparisons with one training seed and pointwise 95% intervals from whole-document resampling within domain.

## Verification

Each preceding reported trainer value is below 24. The next observed value agrees with the first protected pin in the worker metadata and includes an identical, complete evaluation inventory. The precise pre-evaluation decision time is unavailable. If those two sources disagree, this verifier rejects the comparison instead of choosing a different step. Keep scheduler charges and the 500-hour study requirement separate. Only credited synchronized updates count toward the latter.

Use the same environment as the [milestone comparison](README.md).

```sh
python -B -m revision_transfer.clock --root "$ROUND_FOUR" --pilot "$PILOT" > replay.json
cmp revision_transfer/evidence/trainer-24h.json replay.json
```
