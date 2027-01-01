# A limited expansion of the training metadata audit

The original 540 groups represent **528 distinct source and shard pairs**. The same pairs also hold 105 other groups passing the group-level source and size filters. Among 6,219,736 index entries in these additional groups, only **ten** have a length from 262,146 through 1,048,576. English accounts for three and math for seven.

[Design](DESIGN.md) · [Counts](aggregate.json) · [Original bound](../history_ceiling/README.md) · [Matched placement study](../paired_tails/README.md)

| Domain | Additional groups | Additional entries | Long lengths | Extra strict targets at most |
|---|---:|---:|---:|---:|
| English | 32 | 2,623,939 | 3 | 238,796 |
| Chinese | 24 | 1,750,421 | 0 | 0 |
| Math | 6 | 78,752 | 7 | 130,012 |
| QA | 43 | 1,766,624 | 0 | 0 |
| **Total** | **105** | **6,219,736** | **10** | **368,808** |

The last column allows a maximum of one 524,288-position window per record. The first 262,145 positions in a record never count. Together with the earlier once-per-record ceiling of 6,600,873, the expanded ceiling is **6,969,681**, or **0.86547%** of the ordinary 524K budget. This scenario and the unused-suffix design reuse inventory. Their totals cannot be added.

The [scan](study.py) starts with training records admitted under the original [shard-level filter](../../hl-block200/build.py). It forms a positive list of exact source tags and unit directories, checks positive source weights and training provenance exclusions, and reads the index footer. Only matching groups can supply a length column. It reproduces the original size partitions for all 540 groups. The [cross-check](verify.py) uses the same group filter and independently reduces the lengths using Arrow batches and the shortfall from full width.

A matching shard does not establish eligibility for any given example. The bound includes possible duplicates, protected records and material already seen. No token file was read. No additional shard was admitted, and there is no estimate for the rest of Nex. Future balanced training needs a separately vetted inventory with much more English, Chinese and QA coverage.

```sh
python -BS -m unittest discover -s training_shards/tests -q
python -B -m training_shards.study --pilot "$PILOT" | cmp - training_shards/aggregate.json
python -B -m training_shards.verify --pilot "$PILOT"
```

Run in the ICML experiment directory with one CPU thread. The last two commands require the original training metadata. Only the aggregate and its receipt leave the private workspace.
