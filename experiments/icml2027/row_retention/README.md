# Activation retention over a streamed row

The [registered experiment](DESIGN.md) asked whether keeping the vocabulary head and layer activations during each backward pass still saves matrix work after the first segment. **The reduction persisted at 16K and 65K.** Its memory cost was substantial. This is a count of operations and sampled tensor sizes using generated shapes. No H100 throughput or allocator measurement is available from this experiment.

## Results

Two fresh processes per setting produced identical receipts for all 24 settings. The eight single-segment cases reproduced the [previous study](../selective_replay/README.md). The independent arithmetic check covered forward and backward products, projection visits, casts and archive sizes. Both model shapes have 1,013,403,681 parameters. Use the within-row comparison for each decoder.

| Length | Decoder | Reuse one vocabulary cast, GiB | Also retain CE, GiB | Retain CE and layers, GiB | Matrix work saved by retaining both | Archive at end, MiB |
|---|---|---:|---:|---:|---:|---:|
| 16,384 | Masked | 21.71 | 23.37 | 44.80 | 15.88% | 22.06 |
| 16,384 | Causal | 21.65 | 25.19 | 46.61 | 16.16% | 22.06 |
| 65,536 | Masked | 21.99 | 23.64 | 45.07 | 15.88% | 70.25 |
| 65,536 | Causal | 21.89 | 25.43 | 46.85 | 16.16% | 70.25 |

At 65,536 positions the masked model used 9.180 billion counted matrix FLOPs per position with cast reuse, or 7.722 billion retaining both sets of activations. The causal model changed from 9.842 to 8.252 billion. The corresponding changes in sampled peaks were about +23.08 and +24.96 GiB. Keeping just CE activations saved 1.39% and 2.60%. All fractions use cast reuse as the denominator. A lower arithmetic count does not guarantee faster kernels.

The full-row archive includes K/V, raw IDs and the index. It is part of the live state. Do not extrapolate the small change from 16K to 65K to an unbounded context. The [outer checkpoint comparison](../group_replay/DESIGN.md) separately checks the cost of additional recomputation when a longer row spans multiple groups. Any transfer policy will need real distributed measurements, matched outputs, memory reserve, restart and throughput checks.

## Reproduce

[All receipts](evidence.json) · [Derived comparison](comparison.json) · [Independent count prediction](predicted.py) · [Aggregate review](review.py)

Use the project Python paths and one CPU thread. To audit the published results directly from `experiments/icml2027`, add that directory to `PYTHONPATH` and run the first two commands. A new trace additionally requires the training dependencies and verified environment.

```sh
python -B -S -m row_retention.review | cmp - row_retention/comparison.json
python -B -S -m unittest discover -s row_retention/tests -p test_review.py -q

export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pin=bcc21c4bde5487e9fafc2905df473b6f7443943f67c6e5545f68ebe02809d91e
python -B -m row_retention.worker --identity
for out in "$NEW_A" "$NEW_B"
do
  mkdir -m 700 "$out" || exit 1
  for n in {0..23}
  do
    python -B -m row_retention.worker --expected "$pin" --setting "$n" > "$out/$n.json" || exit 1
  done
done
python -B -S -m row_retention.review --pair "$NEW_A" "$NEW_B" | cmp - row_retention/evidence.json
```
