# Does frequency weighting still help with a neural fallback?

The [two-packet training experiment](../guarded_counts/README.md) reduced mean lexical loss under a count fallback. Prediction became worse on most rows. This [registered development experiment](DESIGN.md) tests what happens when the same operation redistributes probability inside the frozen S17 copy mixture. The protected route still incurs its posting probes. No new search, training or tuning is permitted here.

**Status at implementation.** The scorer and its restart path passed synthetic checks. A complete [matched text release](../shared_dev/README.md) is a prerequisite for any development measurement. The worker refuses to generate its source digest until that paired release and its independent checker are present. The design and scorer are published first.

## Cost and checks

Each unit contains two documents at both lengths. The common reader prepares the frozen pair and bank once per length. The scorer repeats the four active, clean-history, masked forward passes per block. It checks exact IDs, original proposals and support weights between two constructions within this replay. The sealed parent retained document totals. Against those records, the scorer checks document and suffix fingerprints, every page choice, work counts, all support summaries and both reference loss sums. The other 28 positions per block reuse the measured inactive sum, which is invariant across these mixtures. Across 256 documents per length this recomputes 8,192 active predictions and reuses 57,344 inactive terms. It does not time a full serving pass.

The neural baseline includes S17's own learned head. The additional reader has coefficient one half. It keeps the same total probability mass on the retrieved IDs while redistributing it according to outside counts. Slots whose standalone proposal would change revert to the original weights. A shuffle permutes counts over distinct IDs per block, separately seeded per document and length. The combined prediction may still change. An independent FP64 dense reconstruction includes duplicate IDs and abstention, checks normalization and yields the top token for each arm. Loss intervals use whole documents with shared resampling across lengths and methods. A second calculation gathers the draws directly, checks all 64 contrasts and intervals and independently repeats the decision thresholds. Any disagreement in these decisions rejects the result, even within rounding tolerance.

## Reproduction

Use the repository root and a private directory with mode 0700. Set `DATA`, `CHECKPOINT` and `SELECTOR` to the same absolute inputs as the protected text run. Set `PARENT` to its completed private directory. Use a fresh `OUT` under the private directory. The source digest must be reviewed separately and held fixed for the run and both reviews.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest --import-mode=importlib -q experiments/icml2027/guarded_neural/tests
python -m guarded_neural.worker identity
python -u -m guarded_neural.worker run \
    --data "$DATA" --checkpoint "$CHECKPOINT" --selector "$SELECTOR" \
    --parent "$PARENT" --out "$OUT" --expected "$APPROVED_SOURCE"
```

Keep the latest `sealed unit` digest in an independent log. After an interruption, append `--resume "$PROGRESS_SHA"` to the run command. The last complete pair and all earlier identities are rechecked. On completion, record the independent `complete` digest as `COMPLETE_SHA`.

```bash
for name in first second
do
    python -m guarded_neural.worker review \
        --data "$DATA" --parent "$PARENT" --out "$OUT" \
        --expected "$APPROVED_SOURCE" --complete "$COMPLETE_SHA" \
        --aggregate "$PRIVATE/$name.json"
done
cmp "$PRIVATE/first.json" "$PRIVATE/second.json"
```

The two reviews read the same sealed measurements. They check reproducibility of the analysis. They are not independent training seeds. Keep row data and credentials private. No derived result can nominate a screen arm, open a locked split or authorize a long-context run.

## Independent review before measurement

A second reviewer checked prefix isolation and replay. We then added comparisons of all retained document support summaries, stronger constraints on top-token transitions, and a second decision calculation directly from resampled document differences. A test at the 0.001 boundary showed that subtracting rounded means and averaging paired differences can fall on opposite sides. An interval can agree to 11 decimal places and still imply a different decision. The worker rejects such a case. It also rejects a changed receipt, altered baseline, stale document order, and any resumed run that tries to overwrite a completed packet.

All 25 focused CPU tests passed on synthetic data including FP32 and BF16 paths. The first boundary test assumed a particular direction of floating-point rounding and failed to distinguish which of two rejection checks fired. Its corrected fixture fixes the sign of the direct difference before testing the trigger. Neither test uses measured development values.
