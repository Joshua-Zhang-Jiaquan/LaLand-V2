# One neural read with a longer sparse index

[Study design](DESIGN.md) · [Step 10,882](evidence/step-10882.json) · [Earlier comparison at shorter lengths](../read_tradeoff/README.md)

## After training at 131K

**A shorter neural reader still scored better with the full index.** F2 at step 11,394 scored 3.136235 nats per target with 65K and one query, compared with 3.140048 at 131K and two queries. The paired reduction was 0.003813 [0.000417, 0.007729]. This advantage changed by −0.000551 [−0.001707, +0.000618] since the earlier measurement.

![Paired effects of shortening the neural history and removing the second query on F2 loss and CPU time](comparison.svg)

[Both checkpoints and all four treatments](TABLES.md) · [Primary record](evidence/step-11394.json) · [Timing methods and checks](../read_time_131/README.md)

The 65K two-query path had the lowest point estimate, 3.136144. At 65K, removing query two changed NLL by +0.000092 [−0.000198, +0.000373]. At 131K the corresponding change was +0.000054 [−0.000219, +0.000340]. At either query count, shortening the neural input reduced loss. The data do not distinguish the benefit of the second query.

The shorter one-query path retained the complete index. Limiting that index to the buffered history increased loss by 0.004516 [−0.002242, +0.012729]. Exchanging the oldest text increased loss by 0.006466 [−0.000418, +0.014841]. Neither establishes a benefit from the part of the index beyond 65,536 tokens.

The timing comparison uses generated IDs on one CPU thread. The separate language test uses 18,432 forced targets in 72 future training records at the time of each snapshot. Their overlap and domain imbalance limit interpretation. A positive result here cannot justify changing the training recipe.

## Before training at 131K

On these 36 reciprocal pairs the shorter configuration scored better in 27 pairs and worse in nine. Both readers used the same full continuation index. At step 10,882 F2 had trained through 65K, so its 131K neural input was an extrapolation. The later comparison above includes its 131K training.

| Neural positions | Queries per block | Nats per target, full index |
|---:|---:|---:|
| 65,536 | 1 | 3.169909 |
| 65,536 | 2 | 3.169792 |
| 131,072 | 1 | 3.174133 |
| 131,072 | 2 | 3.174273 |

The following contrasts are changes in NLL. Negative values favor the change. The same two operations can be applied in either order.

| Change | Nats per target | Paired 95% interval |
|---|---:|---:|
| Shorten the neural input and remove query two | −0.004364 | [−0.007918, −0.001282] |
| Shorten at two queries | −0.004481 | [−0.008054, −0.001396] |
| Remove query two at 65K | +0.000117 | [−0.000106, +0.000348] |
| Remove query two at 131K | −0.000140 | [−0.000365, +0.000074] |
| Shorten at one query | −0.004224 | [−0.007780, −0.001103] |

Shortening the neural input accounts for most of the difference. Removing just the second query had a small, uncertain effect at either length. With no external index the joint change was −0.002318 [−0.007350, +0.003081]. With the buffered index it was −0.004029 [−0.007778, −0.000514].

**The far-history check remains unresolved.** For the one-query short reader, replacing the full index with the buffered index raised loss by 0.004977 [−0.002072, +0.013646]. Exchanging the distant opening raised loss by 0.006924 [−0.000210, +0.015667]. Both intervals span zero. These data therefore do not establish that remote index entries are responsible for the shorter reader's advantage.

The full and short neural readers consume 130,816 and 65,280 clean positions before scoring, respectively. Both index the same 130,816 clean positions. The 256 targets require eight 32-slot blocks, a total of 16 or eight historical queries, and the same number of target vocabulary outputs. These are logical counts. The score replay measures neither throughput nor generation latency.

## Reproduction

Run in `experiments/icml2027` using the [historical CPU environment](../historical_reader/README.md). Use only the authenticated training sources. Each complete replay rechecks the source archive, first-only losses, all two-query cache results and independent exact scans. The two passes over the baseline produced identical bytes. The observed maximum discrepancy against the independent one-query probability calculation was 3.56 × 10⁻¹⁵ nats or less.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider read_cost_131/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","read_cost_131.run",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --archive "$ARCHIVE_10882" \
  --source b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a \
  --receipt 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff \
  --cache aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f \
  | cmp - read_cost_131/evidence/step-10882.json
~~~

For the primary reading supply the two archives, source report hashes and archive receipts in chronological order and the combined cache report hash. All hypotheses concern 72 reused training histories, with three English and 33 mathematics pairs. They cannot select a model or establish broad language quality.

For the paired replay and the chart from the two published reports, run the following from the same directory. Rebuilding the chart requires no model or private inputs.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","read_cost_131.run",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --archive "$ARCHIVE_10882" "$ARCHIVE_11394" \
  --source b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b \
  --receipt 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff b1480525a37c9e003c3aea4c8371187cfbc3407e2ce59aea9253a256a9c48d88 \
  --cache 597a6fc5503291b1e40caaa3a844d3c807acc2310d7b34901a598c36c21e3429 \
  | cmp - read_cost_131/evidence/step-11394.json

python -B -m read_cost_131.report --quality 5ee7aa1e16fc315c71d9af4da141ff15bb74e3d9f1eb2996ecec2fd1c10ba4b7 \
  --timing 10a56e32c12873bd3352c410c939f0e6f488f5bf7c8a413ef9a3121b471c0a86 --format svg | cmp - read_cost_131/comparison.svg
~~~
