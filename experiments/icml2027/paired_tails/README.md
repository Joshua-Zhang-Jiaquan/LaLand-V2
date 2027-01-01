# Pairing unused record endings at 524K

**A metadata-only design would increase within-record exposure 34.94-fold.** It leaves the budget at 805,306,368 ordinary positions per reader at width 524,288. The resulting 0.29531% exposure is small in absolute terms. This design can test sensitivity to distant math text. It cannot establish a general long-context improvement.

[Fixed design](DESIGN.md) · [Aggregate record](summary.json) · [Earlier opportunity bounds](../history_ceiling/TABLES.md) · [Current packing rule](../../hl-block200/build.py)

## What would change?

Of 59 unused record endings that clear the strict distance, 44 have room for two 4,096-token tiles and a 266,240-token guard. Forty have a partner with the same exact source tag. The [planner](__init__.py) finds 634 pairs of host slots within optimizer updates. The shortage is in suitable sources. It places 20 record pairs in 11 of the 128 updates. The 40 placements would replace 12,795,904 positions, 1.59% of the ordinary budget. All previously qualifying positions stay in their rows.

| Domain | Original strict targets | Intact proposal | Exchanged proposal | Pairs | Matched positions |
|---|---:|---:|---:|---:|---:|
| English | 61,690 | 61,690 | 61,690 | 0 | 0 |
| Chinese | 0 | 24,574 | 16,382 | 1 | 8,192 |
| Math | 6,366 | 2,291,896 | 1,284,280 | 19 | 1,122,304 |
| QA | 0 | 0 | 0 | 0 | 0 |
| **Total** | **68,056** | **2,378,160** | **1,362,352** | **20** | **1,130,496** |

A strict target has **more than 262,144** immediately preceding positions in the same record and row. The two proposals differ by exchanging 1,015,808 remote positions within the same updates. Their ordinary label multisets agree even at each position within an update. The original schedule has different text. The 1,130,496 matched positions form a subset of the strict targets in both proposals. They start at least 266,241 positions after the nearest exchanged position. A model could still use the guard alone.

## How to interpret the counts

Overlapping histories, reused source tags, and shared training updates preclude treating each token as an independent trial. Math supplies **99.28%** of matched positions. Some material in an unused ending may be unrelated to its beginning. Changing a training join affects local loss as well as later state. Compare identical final targets with intact, exchanged and shortened prefixes at fixed weights before interpreting any training contrast. For a language claim, prioritize additional long sources outside math and preserve an independent evaluation inventory.

The [scan](scan.py) authenticates the 110 training releases after the initial screen. It matches the 59 parents by group and offset, checks that each occurs once among these releases, and checks distinct registered content and prefix digests among them. It reads training metadata, including offsets and lengths, without reading tokens. Distinct identifiers and digest checks do not guarantee disjoint physical files, semantic independence, unique crops or absence of contamination. Verify actual file extents, tokens, joins and exclusions before considering a release. This study changed no training input or admission decision.

## Reproduce

The [second implementation](verify.py) shares the authenticated metadata join and independently computes tile lengths, host assignment, totals and commitment. Both produced identical canonical JSON. The public unit tests need only Python.

```sh
python -BS -m unittest discover -s paired_tails/tests -q
python -B -m paired_tails.scan --pilot "$PILOT" | cmp - paired_tails/summary.json
python -B -m paired_tails.verify --pilot "$PILOT" | cmp - paired_tails/summary.json
```

The last two commands require the original training metadata. Run with one CPU thread from the ICML experiment directory and keep the underlying member identifiers private.
