# Linear state weight and decoder normalization

[Registered question](DESIGN.md) · [Previous three cells](../aged_linear/TABLES.md) · [Two clean prefixes per view](observation.py) · [Paired statistics](effects.py)

Each neural prefix runs once with full weight on the older half and once at half weight. Each resulting bank and plan feed two decoder invocations that differ only in the background count. All four paths use the same absolute positions, clean keys, ordered exact pages, neural weights and labels. The earlier state experiment supplies three complete cells, including their exchanged versions and aligned pointer controls. For each checkpoint the capture checks 221,184 common FP32 losses byte for byte. It rejects different page choices, unverified private histories and changes to the registered parent.

The new X cell retains the full state while reducing the count. At fixed query and key values this increases the relative linear weight by N / (N − 32,768) in the unclamped range of the [decoder](../architecture/decoder.py). Changing the count can affect hidden states as they move through layers. The overall output need not scale by this factor.

## Reproduce from the experiment directory

Use the authenticated CPU environment, the existing [source archives](../source_131/README.md) and the private archives behind the [earlier aggregate](../aged_linear/comparison.json). The full example values for input commitments are recorded in the two endpoint entries there. Use an isolated private folder per capture. Keep the training packets, raw observations, addresses, pair data and the two checkpoints out of Git.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider count_cross/tests
python -B -m count_cross.capture --step "$STEP" --root "$ROUND_FOUR" --pilot "$PILOT" \
    --source "$SOURCE" --expected "$SOURCE_PIN" --source-receipt "$SOURCE_RECEIPT" \
    --previous-private "$AGED" --private "$DESTINATION" > "$OUTPUT"
~~~

Repeat for 10,882 and 11,394. For recovery supply `--receipt` with the witnessed cumulative hash of the previous complete pair. For verification supply that option with the final digest and `--replay`, then compare the complete signed report with the first run. This validates saved results without invoking the network. The original forward measurements used CPU BF16 autocast.

Use `python -B -m count_cross.report` with `--root` and `--pilot`, followed by two values in chronological order for each of `--source`, `--previous-private`, `--private`, `--archive` (capture report), `--pins` (report SHA-256) and `--receipt` (terminal private hash). This reads and checks both sets of histories. The separate public table verifier checks the summary algebra and historical comparisons. Neither the registered criteria nor their results can admit a training or evaluation job.
