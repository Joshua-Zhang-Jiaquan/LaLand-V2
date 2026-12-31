# One neural read with a longer sparse index

[Study design](DESIGN.md) · [Step 10,882](evidence/step-10882.json) · [Earlier comparison at shorter lengths](../read_tradeoff/README.md)

## Before training at 131K

On these 36 reciprocal pairs the shorter configuration scored better in 27 pairs and worse in nine. Both readers used the same full continuation index. At step 10,882 F2 had trained through 65K, so its 131K neural input was an extrapolation. The primary reading at 11,394 is pending.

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
