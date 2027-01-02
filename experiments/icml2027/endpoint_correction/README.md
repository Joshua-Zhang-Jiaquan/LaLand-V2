# Separate the effect of using a correction from the outcome of training with it

[Design](DESIGN.md) · [Paired 10B endpoints](../wide_language/TABLES.md) · [Earlier intervention](../cycle_four_findings/MECHANISM.md)

## Final flat reader

With the [F2 weights fixed](TABLES.md), the live 16K loss was 3.675814 on CPU. Disabling both the state correction and the pointer adjustment gave 3.675709. The estimated saving from using both was **−0.000105 nats per target** [−0.000282, +0.000071], with 116 documents better and 140 worse. At 4K the corresponding saving was −0.000064. The difference across windows was −0.000041 [−0.000280, +0.000191].

Correcting the state alone gave an effect of −0.000106 at 16K. Adjusting just the pointer contributed +0.000002. The full result does not establish a benefit from executing the second query on ordinary text. The [separate training comparison](../terminal_cost/README.md) includes all changes learned during two runs. The [one-read control](../first_read/README.md) compares F2 with both corrections disabled to F1 on the same CPU path.

The mean absolute discrepancy between the CPU and GPU live values was 0.001572 at 16K. Every contrast above uses paired CPU scores on identical targets. These numbers cannot determine GPU latency, benefit at 524K or training-seed variability.

## Same comparison on the hierarchical reader

[H2 aggregate](evidence/H2.json) · [All fixed-weight contrasts](TABLES.md)

At the final H2 checkpoint the direct benefit of its second query
remained unresolved at both widths. At 16K, running the correction
increased the mean loss slightly. Disabling the correction helped
on 142 of 256 documents. The four domain means pointed in the same
direction.

| History | Both corrections off | Both corrections on | Loss saved by the corrections | Pointwise 95% interval |
|---|---:|---:|---:|---:|
| 4,096 | 3.9036228 | 3.9035155 | +0.0001073 | [−0.0000364, +0.0002569] |
| 16,384 | 3.9095145 | 3.9096544 | −0.0001399 | [−0.0003036, +0.0000232] |

The paired 16K minus 4K change in the effect was −0.0002472 nats
[−0.0004709, −0.0000223]. This secondary interval excludes zero
without adjustment for the other comparisons. Its size is small.
It measures how the correction's effect changes when the same ending
is given more history. It cannot measure distant recall or the training
benefit of a second query. H2 is a descriptive replication with the
same seed as F2. Keep both comparisons separate from the external
reader on 64 familiar histories.

The final record includes 256 paired documents, 64 per domain,
with both widths and all eight scores. The decoder reference matched
on the four required documents. We resumed from the verified prefix
after earlier interruptions. Replay of the stored records reproduced
the aggregate byte for byte, and a second calculation using direct
index resampling reproduced all 15 estimates and pointwise intervals.
The mean absolute CPU versus GPU difference for the live path was
0.001340 nats at 16K. The comparisons above pair scores from the
same CPU path.

To check both public aggregates from `experiments/icml2027`, run

~~~sh
python -B -m endpoint_correction.report \
  --f2 a36c4b258ffcc1525bf0d637df8d8bd399e7795835b9610798f4ccbae0fd4e38 \
  --h2 29b7b7013c6e8c8aa6fe8658d9670d5792f310d0cc0bb40bdbf0c0dc16fce9d9 \
  | cmp - endpoint_correction/TABLES.md
~~~

## Interpreting the intervention

A comparison between F1 and F2 includes everything the two models learned during training. The [scorer](score.py) instead holds a two-query model fixed and switches the state and the pointer bias independently just before decoding. The difference between the two comparisons need not match any particular training mechanism.

For one suffix the scorer builds the prefix once. Two preparations share the prefix. They must agree on the ordered pages and stored memory. Two passes through the decoder give the hidden states. At each of the 64-token vocabulary tiles it evaluates both bias choices and the plain vocabulary loss. Every input is shifted and scored under the standard causal mask. No candidate list is available. A slower reference uses fresh history and direct suffix scoring for every condition. It independently replays the first read inside the original two-query model. The first document in each domain must match that path exactly for both widths and all scores.

Each document yields a private, append-only record after the checks. A binding receipt ties the records to the protocol, exact model bytes, boundary, source panel, implementation and runtime. All 256 source and target digests must agree with the original development report. The public aggregates include discrepancies between the GPU training record and CPU reproduction, in addition to the within-CPU comparisons.

## Reproduction from approved development records

From `experiments/icml2027` use the [historical CPU reader](../historical_reader/README.md). Set `ROUND` to the verified round root, `PILOT` to the development release, `OUT` to a private parent directory and `BOUNDARY` to the independently retained SHA256 of that reader's [boundary summary](../boundary_snapshot/evidence/). Use one empty path per reader. Set `ARM` to `F2` or `H2` only after the respective checkpoint passes its final development check.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m pytest -q --import-mode=importlib endpoint_correction/tests
score_correction() {
  python -B -c 'from historical_reader import launch; import sys; launch(["-m", "endpoint_correction.capture", *sys.argv[1:]])' \
    --root "$ROUND" --pilot "$PILOT" --private "$OUT/$ARM" \
    --arm "$ARM" --boundary "$BOUNDARY" "$@"
}
score_correction > "$OUT/$ARM.json"
```

For an interrupted measurement, supply `--receipt` followed by the independently retained digest of the most recent complete prefix. Preserve every prior record. The full digest covers the SHA256 listing of `bind.json` and all 256 document files, in order. To verify the completed archive, set `RECEIPT` from the final logged message and run

```bash
score_correction --replay --receipt "$RECEIPT" > "$OUT/$ARM-replay.json"
cmp "$OUT/$ARM.json" "$OUT/$ARM-replay.json"
```

Replay performs no model inference. [Summarization](stats.py) repeats the paired draws and computes the effects from the original measurements. The [public checker](report.py) checks algebra and provenance against the rolled-up scores. It cannot reconstruct the individual-document bootstrap from averages alone.
