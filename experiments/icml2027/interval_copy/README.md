# Limit the cost of copying from a distant passage

[Design and proof](DESIGN.md) · [Results](TABLES.md) · [Online predictor](__init__.py) · [Independent calculation](../interval_reference/__init__.py)

**The rule constrained losses, with a measurable cost in average likelihood.** On 72 training histories at step 11,394, the capped predictor saved 0.001652 nats per target over the buffered reader. Removing the cap while leaving the votes unchanged saved another 0.001266 [0.000030, 0.003278]. Fixed odds had a small, uncertain advantage over the capped rule. The [previous full alternative](../guard_replay/README.md) still had the best mean loss among these policies.

## Which histories changed?

The remote expert activated on 70 of 18,432 predictions in only 10 histories. The observed token appeared in its votes 58 times, all in five histories. Five histories improved, five lost ground and 62 were unchanged. Swapping the earliest text pushed average loss up by 0.001656 [0.000111, 0.004181]. A few useful exact repeats can generate a positive average. These observations cannot establish broad gains from reading distant text.

For each history, inspect every contiguous span of targets and take its largest cumulative loss increase relative to the buffered predictor. The largest such increase across the panel fell from 0.691613 nats with the identical uncapped votes to 0.127070 with clipping. Three histories exceeded a quarter bit without clipping and none did with it. Mean worst-span excess fell by 0.018303 [0.000746, 0.042578] cumulative nats. The [earlier full policy](../guard_replay/README.md) exceeded the threshold in 16 histories. It differs in both matching and updating. The estimates use whole reciprocal pairs in two strata and reflect a single model seed on a repeatedly examined, math-heavy sample.

## Reader interface

The continuation index retains at most four recent postings per four-token key. Extend them up to 16 tokens before predicting. When a remote match of at least eight has a strict advantage over the buffered history and all winning postings are remote, the extra expert can vote. Otherwise keep the buffered distribution. Each step updates the buffered evidence and one additional capped log odds. This predictor can reuse the neural output and existing index. The comparisons do not measure a speedup.

Call `Reader(prefix, start, targets)` once for the stream. The argument `start` is the absolute start of the buffered crop. For each target, call `predict()` before observing the token. Apply the predicted neural log weight and additive sparse log masses to the neural distribution. Pass the accepted ID and its original neural NLL to `observe(token, base)`. The returned score is the mixture NLL. The [greedy session](greedy.py) implements the same ordering during incremental generation. A reset starts a fresh loss budget.

## Reproduction

From `experiments/icml2027` use the repository packages and one CPU thread. The two comparison summaries were reproduced byte for byte. The private paired replay also regenerated the previous report, verified the buffered probabilities and checked the new scores and log odds against a separate calculation using the entire visible sequence. Generated IDs at step 10,882 exercised greedy decoding and two forced emissions in both FP32 and BF16 with one and two queries each. No standalone 524K test or held-out data enter these results.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BS interval_copy/table.py --sha256 a661a7686681ce992db0d502e693c49cfe7f8b9154d283ac157bf9d1924cd8bd \
    --generated d916c2c62bb875ee130fccd3bce3884da267458394e7cc25abcc7b5b3d4739fa | cmp - interval_copy/TABLES.md
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider interval_copy/tests interval_reference/tests
~~~

Regenerating the underlying summaries requires the authenticated training-only sources from the [131K archive](../source_131/README.md). Use the verified source receipts from the two original reports in chronological order. Keep the archive private.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","interval_copy.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" --pilot "$PILOT" --archive "$EARLY" "$LATE" \
  --source b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b \
  --receipt 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff b1480525a37c9e003c3aea4c8371187cfbc3407e2ce59aea9253a256a9c48d88 \
  --cache 597a6fc5503291b1e40caaa3a844d3c807acc2310d7b34901a598c36c21e3429 \
  --expected 67c866dce66097918c2ba10bc2b15f1f8e3001f5219dcdd3710dcd29e8edd9f9 \
  --parent 1151aedc9b43190144a7f0b5436588092175f6834f9c49bd9e72c3554101e25e \
  | cmp - interval_copy/comparison.json
python -B -c 'from historical_reader import launch; import sys; launch(["-m","interval_copy.dense",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" | cmp - interval_copy/greedy-10882.json
~~~
