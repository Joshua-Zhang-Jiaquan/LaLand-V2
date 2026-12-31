# Did the gain from older cache history change during 65K training?

[Registered comparisons](DESIGN.md) · [Endpoint protocol](../suffix_history/DESIGN.md) · [First diagnostic](../suffix_history/README.md)

The main estimate is the change in F2's 16K to 65K posterior cache gain with the native 16K neural base. A positive number means the gain grew. A positive swap change means the loss penalty for replacing old cache content grew. The same 55 reciprocal pairs enter both checkpoints. Their pairing and the matched F1 comparison remove differences in the sample. The analysis cannot separate changes in neural predictions from changes in how the cache complements them.

## Results after the 65K stage

[Paired change table](CHANGE.md) · [Frozen aggregates](change.json) · [Step 10,882 report](../suffix_history/f2-f1-10882.json) · [Independent endpoint check](../suffix_history_verify/README.md)

The 16K to 65K sparse-history gain for F2 fell from 0.06138 to 0.05670 nats per target. On the same individuals, the mean change was **−0.00467** [−0.01009, −0.00100]. Replacing the old sparse history still hurt by 0.05845 nats at the late checkpoint. The relative change in length gain for F2 versus F1 was +0.00074 [−0.00092, +0.00280]. We cannot attribute the cache improvement to an extra neural read.

On F2 with native 16K neural context, the fixed equal blend already gained 0.05447 nats from a longer index at step 10,882. Updating the blend within the prediction block added 0.00223 [0.00076, 0.00392] to that length effect. At 65K the posterior improved over the fixed blend by 0.00322 [0.00013, 0.00676] on average. Both registered criteria for weighting passed at 10,882. The direct comparison missed its criterion at 8,954. The change in that advantage, +0.00041 [−0.00003, +0.00095], remains uncertain.

The distribution matters. Only 15 of 55 reciprocal pairs had a better posterior score than the fixed blend at 65K. The longer index itself helped 36 pairs, hurt 18 and tied one, with a median gain of 0.00566. English and Chinese contributed most of the mean length gain. Their means were 0.10321 and 0.17816, compared with 0.00291 in math and 0.01085 in QA. The Chinese estimate includes seven pairs. Each other domain has 16.

An independent causal implementation matched all 384 effect estimates and intervals for each endpoint. Both full trajectory passes produced identical bytes. The index and replay use training records that were still ahead of the data cursor at the two checkpoints. They have since entered training. The matched comparisons describe how much an external index complemented those frozen predictions. Generalization and serving latency need separate evidence.

## Admission and execution

Use the original F1, F2, H1 and H2 promotion decisions at 10,882. First complete and independently review both [source archives](../source_65/README.md) and both [history reports](../suffix_history/README.md). Record the raw SHA-256 of each reviewed history report separately. Supply paths in chronological order. The first report has a frozen digest. The second digest must come from review.

From `experiments/icml2027`, use the [historical CPU launcher](../historical_reader/README.md) with `suffix_trajectory` included in its approved modules. Each private argument points to the original directory with `bind.json` and all 110 pair files. The profile and report arguments refer to the files that produced those archives.

```sh
set -eu
python -B -m historical_reader suffix_trajectory \
  --root "$ROUND" --pilot "$PILOT" \
  --private "$SOURCE_ARCHIVE_8954" "$SOURCE_ARCHIVE_10882" \
  --profile window_gain/evidence/windows-8954.json window_gain/evidence/windows-10882.json \
  --report source_65/evidence/step-8954.json source_65/evidence/step-10882.json \
  --history suffix_history/f2-f1-8954.json suffix_history/f2-f1-10882.json \
  --expected 9674c4431876f9ecf7a23c2b0fa72a079a522abf778d08561ee295fb7b704a6b a7be8088cf89cb7c1d090abb5f7065a8d656596d9c47e50513187c6e9fed66c0 | cmp - suffix_trajectory/change.json
python -B -m suffix_trajectory.table | cmp - suffix_trajectory/CHANGE.md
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
