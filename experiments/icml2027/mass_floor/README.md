# Share the forecast that both context lengths already support

## Development comparison at step 11,650

With a 4K neural input, the [component floor](DEVELOPMENT.md) kept every observed span within a quarter bit of excess over the local posterior. The largest excess was 0.1732858 nats. The full posterior breached that limit on 35 of 40 histories. Its largest excess was 11.7875 nats. This is a meaningful difference in worst-case loss on the measured histories.

The component floor reached 4.323627 nats per target. It beat the near posterior on four of 20 pairs. Its joint criterion failed. The [additional projection](../posterior_projection/DEVELOPMENT.md) did not establish a lower mean loss than the matched scalar rule. Both results are exploratory.

~~~sh
python -BS -m mass_floor.table --development short_report_262/trained-11650.json \
    --sha256 b86c55aed2877fd1bccff3653a3f726b62f621d3c8503ade544fe5b08a5fca2b | cmp - mass_floor/DEVELOPMENT.md
~~~

[Registered hypothesis and bound](DESIGN.md) · [Online calculation](reader.py) · [High precision reference](../mass_reference/__init__.py) · [Paired analysis](stats.py)

The [eight-token rule](../interval_copy/README.md) almost eliminated costly spans on the F2 training sample. It also missed many opportunities to copy. This experiment keeps all the matching rules of the original two suffix predictors. It asks how far to move from a near prediction toward the full one while limiting losses on any contiguous span. The primary comparison is a 4K neural input with a 262K index. The older 131K training measurements are descriptive.

## What changed on the 131K training histories?

At F2 step 11,394 with a 65K neural input, the [full results](TRAINING.md) show lower mean loss than the near predictor by **0.005790 nats per target** [0.001749, 0.010903]. Only 14 reciprocal pairs improved, 21 worsened and one tied. Gains on a minority of pairs determined the positive mean. Thirty-three of 36 pairs were math. Replacing the remote history increased loss by 0.005931 nats.

The main benefit is control of losses on short passages. In 72 intact histories the largest cumulative excess was 0.173226 nats. The allowance was 0.173287. The uncapped alternative exceeded the allowance on 16 histories, with a maximum of 3.740666. It also beat the proposed rule on mean loss by 0.001961 nats [0.000114, 0.004593]. Against a simple cap with no overlap calculation the advantage of the proposed reader was 0.000135 [−0.000063, 0.000348]. This sample does not establish a need for the overlap calculation.

### Numerical repair

The first replay failed the 2 × 10⁻¹⁰ absolute tolerance on the proposed weight. On an independent scan, three weights disagreed by more than that limit, with maximum error 2.44 × 10⁻⁹. Both child posteriors can be close to one. Subtraction of rounded coefficients loses relative precision in the small deficit. Differencing nearly identical NLLs can also discard an increase in the remaining allowance.

For log odds b ≥ a, the reader now computes the posterior difference as σ(b)σ(−a)(1 − exp(a − b)). Reversing the order changes the sign. To update the allowance near equality it differences the two mixtures before taking logs. If p and q are the two posterior weights before halving, P the observed neural probability and u and v the two fractions of the sparse vote on the accepted ID, then 2(F − B) = (q − p)(u − P) + q(v − u). A child without a vote has posterior weight zero in this expression.

The [17 generated cases](tests/test_close.py) check the current and following weights. Both complete replays agreed byte for byte. Across the four panels maximum weight error fell to 7.44 × 10⁻¹⁵. The [greedy check](greedy-10882.json) reproduced the original report exactly. We kept the original reference, tolerance, data and decision rule.

~~~sh
python -BS -m mass_floor.table --sha256 74d88313054d2ba8373b6b3b1ae8fb119eb2e66914b60e56e20f82310a20bc98 | cmp - mass_floor/TRAINING.md
~~~

## What the reader does

1. Look up the last four IDs once. Form a near forecast from the cropped posting list and a long forecast from the whole list. Both reuse the neural probability for each ID.
2. Sum the votes for a repeated successor. Compare the two weights on every component used by the near predictor, including the shared neural output. The largest relative decrease gives a conservative bound on how far a token probability can fall.
3. If the possible decrease is small, use the long forecast directly. Otherwise limit its share to keep at least half of the available probability allowance in the worst case. Observe the chosen token, update the two suffix predictors and update the allowance.
4. Keep this state across block boundaries. Starting a new recipient resets the quarter-bit budget.

The [proof](DESIGN.md) holds against the near posterior on a common history. It allows a strong distant prediction to replenish the allowance. It cannot guarantee an improvement in average likelihood, correct generation or a benefit from the oldest matches. A second query to the model or a second projection over the vocabulary is unnecessary. The index still grows with the history up to its fixed limit. This implementation has no matched hardware timing.

## Numerical checks and usage

Use `Reader(prefix, start, targets)` from `mass_floor.reader`. Set `start` to the absolute beginning of the near prefix. Call `predict()` before each observation. Apply the returned log weight on the neural distribution and add the sparse masses in probability space. Then call `observe(accepted_id, neural_nll)`. The posterior odds and the allowance use three scalar coordinates. The cap-only control retains its log odds after a miss so even an extremely unlikely hit can restore them. Subtracting two nearly equal losses from the allowance can lose that information.

The [generated greedy check](greedy-10882.json) at F2 step 10,882 used 12 emissions per configuration. In both FP32 and BF16, with one and two queries, all greedy choices matched a dense calculation. The maximum loss disagreement was below 9 × 10⁻¹⁶ nats, comparing two ways to score the same neural emissions. The separate comparison with full-block neural execution had up to 5.12 × 10⁻⁵ nats of arithmetic difference. The generated check does not measure quality.

Run from `experiments/icml2027` in the repository environment. A standalone test can use generated inputs only. The greedy report needs a mounted model but uses no measured text.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider mass_reference/tests mass_floor/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","mass_floor.dense",*sys.argv[1:]])' \
    --root "$ROUND_FOUR" | cmp - mass_floor/greedy-10882.json
~~~

The two measured paths are replays. They never create model predictions from an incomplete archive. Supply the two [training archives](../source_131/README.md) in step order and the complete [short-reader archive](../short_reader_262/README.md) with its witnessed receipt, public summary and separate file digest. Do not share the private inputs.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","mass_floor.run",*sys.argv[1:]])' \
    --root "$ROUND_FOUR" --pilot "$PILOT" training --archive "$EARLY" "$LATE"
python -B -c 'from historical_reader import launch; import sys; launch(["-m","mass_floor.run",*sys.argv[1:]])' \
    --root "$ROUND_FOUR" --pilot "$PILOT" development --private "$SHORT" \
    --archive "$SHORT_SUMMARY" --pin "$SHORT_PIN" --receipt "$SHORT_RECEIPT" \
    --boundary "$BOUNDARY" --chain "$CHAIN"
~~~

On the earlier training panel, the original cache calculation and ordered posting commitment must be reproduced. On the 262K panel the native summaries and sparse likelihoods must agree with the original development replay. A separate 128-digit decimal calculation checks every observed predictive score and both mixture coefficients and the pre-prediction allowance. The reference accepts finite base losses up to 500 nats. The [public checker](table.py) verifies digests, controls and summary arithmetic. It cannot reconstruct the private word-level measurements from these means.
