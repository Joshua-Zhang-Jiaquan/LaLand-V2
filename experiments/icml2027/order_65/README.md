# Which value does each reader keep at 65K?

[Registered plan](DESIGN.md) · [Two-reader replay](evidence/both-8954.json) · [Exploratory cross-reader comparison](evidence/supplement-8954.json)

Both readers saw the same 40 development backgrounds, 20 English and 20 Chinese, at training step 8,954. Each background has an intact, removed, updated and unrelated-key condition. The 400 binary native checks including stale indicators matched the GPU records. Two complete replays produced the same bytes. An independent calculation recovered all 70 within-reader contrasts and the signed difference in gains.

| Ordered evidence | F2 latest / 40 | H2 latest / 40 | H2 minus F2, percentage points [95% interval] |
|---|---:|---:|---:|
| Native | 24 | 35 | +27.5 [10.0, 45.0] |
| Cue selection | 24 | 35 | +27.5 [10.0, 45.0] |
| Newer first | 26 | 36 | +25.0 [7.5, 42.5] |
| Cue selection then newer first | 26 | 36 | +25.0 [7.5, 42.5] |
| Older first | 12 | 26 | +35.0 [17.5, 52.5] |

**The prespecified policy comparison did not clear its threshold.** Cue selection followed by newer-first ordering improved F2 by 5.0 points [0.0, 12.5] and H2 by 2.5 [0.0, 7.5]. The difference in increments was 2.5 points [−5.0, 10.0]. Both readers retained all intact and unrelated answers and produced zero removed-target matches under all five policies. Reversing the order mattered more. H2 improved by 25 points [12.5, 40.0] when moving from older first to newer first. F2 improved by 35 [20.0, 50.0]. Native already put the newer evidence first on 35 out of 40 updates.

The cross-reader differences above are exploratory. On native ordering H2 alone answered 14 updates correctly, F2 alone answered 3 and the two agreed on correctness 23 times. H2's net gain was nine cases in Chinese and two in English. The sample is small and reused. These readers differ in training architecture and ordinary language loss. No single module, mechanism for resolving revisions or general reasoning advantage is identified.

## Reproduction from the completed archive

The published [first half](evidence/f2-8954.json) equals the F2 statistics in the combined result. After the original two-reader development run, use the completed private archive with the registered reader implementation. The separate [integer resampling check](paired.py) authenticates the archive, replays the paired intervals and reports cross-reader effects. Both replays keep each background together and resample within language.

```sh
pin=$(python -BS -c 'import json; print(json.load(open("order_65/evidence/both-8954.json"))["receipt"])')
python -B -m order_65.run --root "$ROOT" --pilot "$PILOT" --private "$PRIVATE" --receipt "$pin" --replay | cmp - order_65/evidence/both-8954.json
python -B -m order_65.paired --private "$PRIVATE" | cmp - order_65/evidence/supplement-8954.json
```

## Earlier F2 interim result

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
