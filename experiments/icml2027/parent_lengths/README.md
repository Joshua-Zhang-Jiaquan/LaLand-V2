# Contiguous training opportunities in the admitted inputs

**Only four of the 2,841,179 ordinary training records can fill a 524,288-token window.** They all belong to the math domain. No intact 524K example survived packing in the current training rows. This inventory concerns the 110 registered training releases after the initial 128 updates. It says nothing about independent testing or the whole Nex corpus.

[Protocol](DESIGN.md) · [Complete count](opportunities.json) · [Independent endpoint check and allocation bound](placement.json) · [Continuity in the current schedule](../continuity/README.md)

## What the row boundary removes

The original packer consumes a record up to the remaining space in a row. The rest of that record is skipped. The selected records contain 9,021,809,304 positions. The 244,260 ordinary rows include 7,449,668,352 of these. The remaining 1,572,140,952 positions are suffixes. Roughly 1.31B such positions came from the 16K stage alone. The totals include the 15,936-position adjustment and exclude the linked rows.

| Window size | Complete windows inside current members | Possible from original records | Possible from discarded suffixes only |
|---:|---:|---:|---:|
| 65,536 | 777 | 7,709 | 5,076 |
| 131,072 | 94 | 1,682 | 1,201 |
| 262,144 | 2 | 114 | 64 |
| 524,288 | 0 | 4 | 3 |

These are counts of nonoverlapping windows **at one length at a time**. The columns describe overlapping alternatives. They cannot be added. A single record may contribute multiple windows. A long source record also need not be semantically coherent.

For a 256-token continuation with **strictly more than 262,144** preceding tokens from the same source, the current schedule admits two ordinary members, the full records admit 107 and the discarded suffixes admit 59. Among those 59 suffixes, 56 are math, two are Chinese and one is English. There are no qualifying QA suffixes.

[The original audit](../continuity/README.md) counted 68,058 targeted positions with **at least** 262,144 prior positions. Requiring strictly more removes one position from each of two members, leaving **68,056**. The one-token convention is important for distance claims.

## A future curriculum with unique sources

As an exploratory calculation after the inventory, keep the exact number of ordinary rows in each domain at each stage. Assign the widest stages first and use at most one window per source record across all four stages. This gives the maximum fills in descending order of priority under those rules. For each domain, every record eligible at a wider stage also fits every shorter stage. Assigning one such record consumes a single eligible source in each remaining set, regardless of which eligible record was chosen.

| Width | Ordinary row slots | Possible rows using full records | Possible rows using only suffixes |
|---:|---:|---:|---:|
| 524,288 | 1,536 | 4 | 3 |
| 262,144 | 3,072 | 104 | 56 |
| 131,072 | 6,144 | 1,450 | 1,068 |
| 65,536 | 24,576 | 3,909 | 2,369 |

The 524K stage could fill at most **0.26%** of its ordinary rows in this exercise. Suffixes from the same parent stay in the training family. Even a complete repack of these inputs cannot establish broad long-document language quality. The results motivate separately sourcing longer records and keeping packed modeling, within-document modeling and controlled distant retrieval as separate outcomes. No current row or assignment was changed.

## Checks

The [first calculation](./__init__.py) verifies all ordinary records in 540 training index groups by exact offset and checks every non-final member was consumed in full. Only offset and length columns were used. The [second calculation](allocation.py) rebuilt the final-member counts from a separate Arrow inclusion join over 520 groups, recovering all 244,260 endpoints. Both calculations reproduced byte for byte. They compare the existing continuity measures across all scheduled long widths. The original screen, underlying token arrays, held-out data and individual case predictions are outside this analysis.

Run from `experiments/icml2027` with the registered training bundle and original stage index available. The output contains aggregates only.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m parent_lengths --pilot "$PILOT" | cmp - parent_lengths/opportunities.json
python -B -m parent_lengths.allocation --pilot "$PILOT" | cmp - parent_lengths/placement.json
```

## Scope for finding other long records

After observing the selected records, we checked the [prespecified size bound](SOURCE_BOUND.md) on all **21,673,712** index entries across those same 540 groups. Of these, 17,752,531 are shorter than 1,024, 3,921,180 have lengths from 1,024 through 1,048,576 and one exceeds that upper limit. The [aggregate](supply.json) projects only the length column. It does not identify or authorize any new example.

**All four in-range 524K records were already selected.** They occupy the same math domain. The findings leave open the availability of longer material in other groups or other corpora. Existing synthetic supervision can still test controlled retrieval on a 524K stream.

| Width | In-range records at least this long | Already represented | Upper bound on other records | Possible new assignments, widest first | Minimum unfilled ordinary slots under that priority |
|---:|---:|---:|---:|---:|---:|
| 524,288 | 4 | 4 | 0 | 0 | 1,536 |
| 262,144 | 178 | 108 | 70 | 70 | 3,002 |
| 131,072 | 2,572 | 1,558 | 1,014 | 944 | 5,200 |
| 65,536 | 8,845 | 5,467 | 3,378 | 2,364 | 22,212 |

Here each ordinary slot must be filled with one **additional** record from its own domain. A longer record can be used at just one width. Apply the descending priority from the previous calculation. These extra records may include duplicates, other assignments, contamination exclusions and disallowed examples. At 262K, 68 of the 70 are math. English and Chinese have one each. QA has none. Repacking the original data and allocating new data are separate scenarios competing for the same slots.

For a subsequent comparison, require separate counts for whole records, packed rows and linked answers, with disjoint sources for training and evaluation. Search outside these groups for long, continuous records using a training-only source register and the original exclusion checks. Reserve intact examples for balanced domains before packing. A shortage should be reported per domain. A change of length limit would require a fresh accounting of packing, duplicate handling and allocation. No assumption about the number of usable records elsewhere enters this calculation.

The [size scan](supply.py) reproduced byte for byte. A [separate Arrow reduction](verify.py) read groups by domain, counted lengths above each threshold, then subtracted over-limit records. It reproduced all 16 domain and length ceilings and four size partitions. Both readers use the same authenticated training group roster. A brute-force tiny allocation check covers priority, capacity and reuse.

```bash
python -B -m parent_lengths.supply --pilot "$PILOT" | cmp - parent_lengths/supply.json
python -B -m parent_lengths.verify --pilot "$PILOT"
```
