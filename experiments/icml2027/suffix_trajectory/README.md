# Did the gain from older cache history change during 65K training?

[Registered comparisons](DESIGN.md) · [Endpoint protocol](../suffix_history/DESIGN.md) · [First diagnostic](../suffix_history/README.md)

The main estimate is the change in F2's 16K to 65K posterior cache gain with the native 16K neural base. A positive number means the gain grew. A positive swap change means the loss penalty for replacing old cache content grew. The same 55 reciprocal pairs enter both checkpoints. Their pairing and the matched F1 comparison remove differences in the sample. The analysis cannot separate changes in neural predictions from changes in how the cache complements them.

## Admission and execution

Use the original F1, F2, H1 and H2 promotion decisions at 10,882. First complete and independently review both [source archives](../source_65/README.md) and both [history reports](../suffix_history/README.md). Record the raw SHA-256 of each reviewed history report separately. Supply paths in chronological order. The first report has a frozen digest. The second digest must come from review.

From `experiments/icml2027`, use the [historical CPU launcher](../historical_reader/README.md) with `suffix_trajectory` included in its approved modules. Each private argument points to the original directory with `bind.json` and all 110 pair files. The profile and report arguments refer to the files that produced those archives.

```sh
set -eu
python -B -m historical_reader suffix_trajectory \
  --root "$ROUND" --pilot "$PILOT" \
  --private "$SOURCE_ARCHIVE_8954" "$SOURCE_ARCHIVE_10882" \
  --profile window_gain/evidence/windows-8954.json "$WINDOWS_10882" \
  --report source_65/evidence/step-8954.json "$SOURCE_REPORT_10882" \
  --history suffix_history/f2-f1-8954.json "$HISTORY_10882" \
  --expected 9674c4431876f9ecf7a23c2b0fa72a079a522abf778d08561ee295fb7b704a6b "$REVIEWED_HISTORY_SHA256_10882"
```

The endpoint digests bind the source reports and profile digests. The source verifier checks both ordered inventories, cumulative receipts, original neural summaries and the later promotion chains. The cache replay checks all sparse histories against the direct scan. A private function copy captures the ordered token digest while forwarding the original material unchanged. Both cache summaries must reproduce exactly. Any failure stops the comparison. No missing archive is scored or repaired.

## Output

Standard output is one aggregate JSON object. `results.F2_native16.all.posterior_length` holds the main mean, domain means and paired percentile interval in nats per target. The `paired_native16` and `paired_cued65` groups compare F2's change with F1's. Each group has `all`, `first` and `later` estimates. Only aggregate values and report and implementation commitments leave the process.

Do not use these previously studied training members for model selection, held-out claims or promotion. The 10,000 paired draws quantify sampling variability on one seed. A difference between endpoint effects cannot establish a causal training effect.

## Generated checks

The tests exercise the frozen summary and replay interfaces with synthetic records. They replace the private archive loader and the sparse scan in the fixture. They also compare the paired intervals with direct sampling of reciprocal pair indices.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s suffix_trajectory/tests -v
```
