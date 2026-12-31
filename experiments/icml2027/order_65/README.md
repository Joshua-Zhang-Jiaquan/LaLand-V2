# F2 revision behavior at 65K

**Interim result on all 40 F2 backgrounds.** [Registration](DESIGN.md) · [Primary replay](evidence/f2-8954.json) · [Earlier 16K order comparison](../revision_order/README.md)

The latest value was correct 24 times under the native lookup and 26 with newer-first after cue selection. The primary paired change was +5.0 percentage points [0.0, 12.5]. Both gains were on English cases, with no losses in either language. The lower endpoint equals zero. This cannot pass the positive lower bound specified before the comparison. All 200 native CPU decisions, including the 40 stale indicators, matched the training-side GPU records.

| Policy | Latest correct | Stale | Updated address pairs changed | Correct on intact | Exact after removal | Correct with unrelated key |
|---|---:|---:|---:|---:|---:|---:|
| Native | 24 | 16 | 0 | 40 | 0 | 40 |
| Cue only | 24 | 16 | 0 | 40 | 0 | 40 |
| Newer first | 26 | 14 | 5 | 40 | 0 | 40 |
| Cue then newer first | 26 | 14 | 5 | 40 | 0 | 40 |
| Older first | 12 | 28 | 35 | 40 | 0 | 40 |

Changing the order between newer-first and older-first reversed 14 answers in favor of the latest value and none in the other direction, a +35.0 point difference [20.0, 50.0]. The two directions change only the order of the retrieved pair. This demonstrates sensitivity to presentation on these prompts. Native already chose the newer-first pair on 35 of the 40 updates. The cue rule did not change any updated address pair. It changed one intact, 27 removed and 17 unrelated pairs without changing these binary control outcomes.

All intervals resample the complete background within each of the two languages, with 10,000 draws at seed 42. These are reused constructed development questions with four-token answers. Correlated results on 40 cases cannot establish reliable handling of arbitrary revisions or natural prose. The [packed language check](../cued_65/README.md) measures a different effect of the same cue selector.

## Verification

The primary reader finished first. Its complete prefix was read twice with a pinned receipt. The [independent calculation](primary.py) uses one matrix multiplication over concatenated stratum weights. It never opens observations of the second reader. The report leaves the two-reader decision unset. Compare its counts, edits, native mismatches, paired estimates and intervals to the F2 part of the full replay before publishing a cross-reader contrast.

Run from `experiments/icml2027` with the repository's single-CPU-thread environment. Use the original private roots and the prefix digest committed in the report.

```sh
pin=$(python -BS -c 'import json; print(json.load(open("order_65/evidence/f2-8954.json"))["receipt"])')
python -B -m order_65.primary --root "$ROOT" --pilot "$PILOT" --private "$PRIVATE" --receipt "$pin" | cmp - order_65/evidence/f2-8954.json
```
