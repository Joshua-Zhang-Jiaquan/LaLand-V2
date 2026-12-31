# When a fact is revised, which version does the reader use?

Reversing the order of the two selected pages changes the flat readers' answers dramatically. H1 retains 119 of 128 latest answers when the earlier page is presented first. F2 retains 17. Both see the same two pages as in their own later-first conditions. The [design](DESIGN.md) locked this comparison at step 4,096, after inspecting native development scores.

| Reader | Native latest / stale | Later first | Earlier first | Change in latest rate, percentage points [95% interval] | Dual support, later → earlier |
|---|---:|---:|---:|---:|---:|
| [F1](evidence/swap-F1-4096.json) | 92 / 30 | 110 / 12 | 16 / 106 | −73.44 [−84.38, −60.94] | 100 → 6 |
| [F2](evidence/swap-F2-4096.json) | 97 / 25 | 115 / 7 | 17 / 105 | −76.56 [−87.50, −64.84] | 105 → 7 |
| [H1](evidence/swap-H1-4096.json) | 121 / 1 | 121 / 1 | 119 / 3 | −1.56 [−3.91, 0.00] | 111 → 109 |
| [H2](evidence/swap-H2-4096.json) | 119 / 3 | 121 / 1 | 113 / 9 | −6.25 [−8.59, −3.12] | 111 → 103 |

Each row covers 128 questions on eight linked development documents. Six answers per condition matched neither complete four-ID version. Eligibility covered 116 questions, including all 111 with both versions present. Compared with native order, later-first changed 23 address tuples and earlier-first changed 93. Dual support counts use 111 as the denominator. The two versions had distinct first tokens in every question. The first-token latest and stale counts equal the corresponding full-answer counts in each condition. No native answer differed from the recorded GPU answer. Each interval uses 10,000 paired document draws stratified by language, seed 42. Intervals describe a small fixed panel and a single training seed.

This isolates sensitivity to the order of retrieved pages. A correct answer could still reflect positional cues or the layout of the generated documents. The [position intervention](../revision_pivot/DESIGN.md) moves records to test this. These results do not establish general recency reasoning or a benefit in ordinary language modeling.

## Reproduction

From `experiments/icml2027`, set `ROOT` to the cycle-four run, `PILOT` to the source of the registered development documents and `PRIVATE` to a new protected output directory. Set `CKPT` to the appropriate `binding.identity.checkpoint` in the linked file. Keep one directory per arm and restrict CPU libraries to one thread.

```sh
python -B -m revision_intervention --root "$ROOT" --pilot "$PILOT" --arm F2 \
  --expected "$CKPT" --private "$PRIVATE"
```

To recompute aggregates from the original protected records, append `--replay --receipt "$RECEIPT"` using the matching file's receipt. Each saved aggregate matched this replay byte for byte. No held-out tasks, new model training or selector changes were used.
