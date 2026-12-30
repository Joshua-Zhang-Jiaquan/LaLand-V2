# Measuring the first ID from the greedy Qwen reference

The existing [benchmark adapter](../benchmark_adapters/reference.py) receives a completed list from the [local decoder](../../../laland/hl_reference.py). It has no observation of the first emitted ID. Dividing total time by the number of tokens would mix prefill and later decode steps. This diagnostic makes a second generation pass for each already approved blind batch.

The current `first-greedy-id-v2` uses the [shared synchronized clock](../benchmark_adapters/execution.py). Its outer interval spans encoded host rows through decoded host answers. For a native request, the adapter rebuilds its tokenizer from the verified local snapshot's bytes before it reads a prompt. Earlier timing records need a separate scope label. The saved [miniature integration check](tiny.json) compares generated IDs and vocabulary handling only.

## Timing contract

The first pass uses the unmodified greedy generation arguments. On the second, a stopping check reads the first appended ID of each row onto the host and synchronizes the model devices. It always returns a false stop mask. It requires one new position per step, the same batch width, a single first observation, the correct first IDs, and a step count matching the longest returned sequence. EOS as the first output counts as an observable stop, even with an empty text answer. The complete ID sequences must match the first pass, including the position of EOS. The observer requests no model changes or user-visible output.

For both passes start after the input IDs and mask are on the model device. Stop after the host obtains and trims the complete ID sequences. This excludes tokenization and decoding of IDs into text. The separate outer batch time includes both calls and the adapter's work inside the timed section. Record their sum for accounting. Loading, auditing, idle time and any aborted attempts still require a separate scheduler ledger.

Group measurements by actual batch size. A final batch of one must not contribute to an eight-request latency claim. Each quantile is over synchronized batch observations. No multiplication or division by the number of rows turns a batch completion into an individual request latency. Always report the extra pass. The instrumented run follows the ordinary run and can benefit from warmed caches. Its ratio to the first run is descriptive.

LaLand [returns the first completed block](../evaluation/inference.py) after the residual prefix. The autoregressive reference exposes its first token. These measure when the first ID can be observed under each interface. They are not aligned single-token kernels. The additional pass cannot contribute to the serving gate or benchmark accuracy. No prompt, grade, prediction, per-request timing or sequence is exported.

## Evidence and use

The [CPU integration record](tiny.json) came from two runs of [the local fixture](tiny.py). It constructs a fresh 38,672-parameter network with one linear attention layer and one full attention layer using the installed `Qwen3_5MoeForConditionalGeneration` class. Only 64 of 80 randomly initialized token rows can be emitted. No repository, weight file, prompt or tokenizer was downloaded. The software used its PyTorch fallback on CPU.

We tested FP32 and BF16, batches of one and eight, and generation limits of one and six, for eight comparisons covering 36 requests. The observed path, ordinary path and direct decoder call agreed on every output ID. The results reproduced byte for byte. The [inventory test](tests/test_receipt.py) checks the exact receipt. The 16 separate [tests](tests/test_profile.py) cover EOS, mixed-length completions, a short last batch, changed outputs, missing observations, time ordering, device limits and failure before access. This verifies the integration on the recorded stack. It supplies no latency estimate for a trained model.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest --import-mode=importlib -q experiments/icml2027/reference_latency/tests
python -m reference_latency.tiny > "$OUT/tiny.json"
cmp "$OUT/tiny.json" experiments/icml2027/reference_latency/tiny.json
```

Use a fresh `OUT` directory. The fixture was tested with Transformers 5.3.0 and the Torch build in the receipt. A production run would require independent approval of the release, both passes and their cost, a [verified local base snapshot](../reference_audit/README.md), the original [panel preflight](../benchmark_review/README.md) and a loader bound to the approved files. The [entry point](profile.py) calls the additional native preflight before reading a request stream. It accepts the verified reference instance, the independent `checkpoints` digest, the indexed variant of the locked panel, that model's encoder, the blind request stream and a batch cap of one or eight. As with the original adapter, deployment must attest that the in-memory model came from the verified snapshot. The code cannot prove the model's provenance from its Python class alone.

Only native base text generation is in scope. Choice scoring, code execution, context extension and training are excluded. Any new generation implementation needs its own callback compatibility and paired output check. This diagnostic neither loads a real reference nor authorizes any benchmark.
