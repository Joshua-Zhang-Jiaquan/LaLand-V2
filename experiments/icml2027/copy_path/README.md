# Following the same source passage

## Primary replay at 524K

The [final F2 replay](PRIMARY.md) used the 4K neural window with up to four positions carried forward. The loss was **4.187981** nats per target. Compared with the original full continuation posterior, tracking saved 0.020755 and won on 16 of 20 paired histories. The simultaneous interval of [−0.187044, +0.228555] includes zero. A simpler carry rule that ignores source identity was almost tied. The mean saving over it was 0.000023 and became −0.000834 after removing the three largest gains.

None of the seven simultaneous intervals established a gain. These data leave the marginal contribution of source identity uncertain. The [short-window comparison](../short_endpoint/README.md) separates benefits of adding an index from benefits of tracking positions within it.

~~~sh
python -BS copy_path/table.py copy_path/trained-11778.json \
    --sha256 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b | cmp - copy_path/PRIMARY.md
~~~

## Exploratory replay at 262K

[Tracking continuation positions](EXPLORATORY.md) yielded 4.312675 nats per target for F2. It beat the original full posterior in 16 of 20 pairs. Its mean advantage over carrying the same evidence without a position key was only 0.000106 nats per target [−0.028993, +0.029206] under the family of seven comparisons. Each simultaneous band spans zero. The role of position and the benefit of the oldest entries remain open. Keep both controls in the primary 524K comparison.

~~~sh
python -BS copy_path/table.py copy_path/trained-11650.json \
    --sha256 251c14d472352dc24cb3729bb96efe031544e3ac90147fb5cf36de7308306ffe | cmp - copy_path/EXPLORATORY.md
~~~

Can a causal continuation index use evidence about **where** a match came from? A repeated phrase may end at several positions, each predicting the same next token. The [predictor](./__init__.py) keeps their probabilities separate. After each observed token it retains credit for the positions that predicted that token. A posting can inherit credit on the next step only from its immediate predecessor. See the [fixed design](DESIGN.md) for the recurrence, controls and decision rule.

There are two comparisons. A step 11,650 development replay is exploratory. The primary comparison uses step 11,778 and the same 40 constructed histories. Both score every one of the original 10,240 targets on F2, including mismatches. Neither accesses the sealed split. Success on this panel would establish a difference in causal predictive likelihood under this intervention. Evidence about language modeling on new documents or retrieval that cannot be solved by copying would require separate data.

## Local checks

Run from `experiments/icml2027` in the [historical reader environment](../historical_reader/README.md). The independent check uses Python decimal arithmetic and unnormalized path masses. The panel runner also checks numerical agreement and the near and full path scores against the parent.

```bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BS -m unittest discover -s copy_path/tests -p test_reference.py -v
python -B -m unittest discover -s copy_path/tests -v
```

## Replay a verified parent

Use `STAGE=11650` with the [short reader](../short_reader_262/README.md) or `STAGE=11778` with the [final replay](../short_endpoint/README.md). Set `PILOT` to the canonical pilot folder containing the constructed long development panel. Use the original operator's mode-0700 archive for `PRIVATE` and absolute paths for two independently produced parent aggregates, `FIRST` and `SECOND`. Supply the independently verified aggregate SHA-256 as `EXPECTED` and the private archive digest as `RECEIPT`. At the final step also supply `SOURCE`, the verified digest of the full neural replay. Run twice with separate output paths and compare the complete bytes. Keep private records outside the repository.

```bash
set -euo pipefail
extra=()
if [ "$STAGE" = 11778 ]; then extra=(--source "$SOURCE"); fi
for pass in 1 2; do
    python -B -m copy_path.run --stage "$STAGE" --pilot "$PILOT" \
      --private "$PRIVATE" --first "$FIRST" --second "$SECOND" \
      --expected "$EXPECTED" --receipt "$RECEIPT" "${extra[@]}" \
      > "$OUTPUT.$pass.json"
done
cmp "$OUTPUT.1.json" "$OUTPUT.2.json"
sha256sum "$OUTPUT.1.json"
```

Each recipient builds its own index from the visible prefix. Swapped and buffered histories use the same online order. The archive supplies only the original 4K neural scores. All neural parameters, the base pointer and the training curriculum stay fixed. Distinguish an improvement over the existing predictors, a benefit from source identity, and a benefit from distant history. Each has different controls. The seven simultaneous bands govern these decisions.
