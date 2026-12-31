# A BF16 discrepancy in the incremental attention calculation

[Design](DESIGN.md) · [Disagreement counts and layers](TABLES.md) · [Implementation](../fixed_attention/README.md)

**Restoring both attention dimensions recovered the reference logits and decisions on both generated requests.** We obtained the same report in two separate processes. The first experiment found one changed greedy ID in 64 decisions on a prefix with no exact suffix hits. Restoring either axis removed that flip, but restoring the key axis alone left nine different logit vectors and restoring the query axis alone left 58. Greedy agreement missed both discrepancies.

For each accepted step, we hashed the input and output of the current row of four projections in all 28 decoder layers. Across both requests every first mismatch occurred just before an attention output projection. The QKV projection at that layer still agreed. Earlier slots can affect later predictions through cached states. This localizes the first observed difference but does not isolate one floating-point operation. With both axes restored, all 28,672 current-row fingerprints agreed across 128 decisions. The normalized posterior comparisons also agreed. Neither input is natural text.

## Computation

The variable shape computes one query row over 49 to 80 keys as the block fills. Restoring both axes computes 32 query rows over 80 keys at each decision. It masks placeholder keys to the right of the active position. This brings back the original attention matrix cost. All incremental variants run the QKV, output and feed-forward projections on one new slot per layer. The [separate timing plan](../aligned_time/DESIGN.md) tests that remaining saving against the original and prepared weights.

## Reproduction

In `experiments/icml2027`, use the project dependencies. The public checks use generated inputs and aggregate counts. The private measurement requires the original checkpoint in the verified round-four folder. Keep the slot digests and unaggregated observations private.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s attention_numerics/tests
python -B -m unittest discover -s fixed_attention/tests
python -B -m attention_numerics.table --sha256 fbd036bdda22bf7c42765e3e9eb8c7db895ab61b9d4a2e851735045b89ba52d8 | cmp - attention_numerics/TABLES.md
python -B -c 'from historical_reader import launch; import sys; launch(["-m", "attention_numerics.run", *sys.argv[1:]])' --root "$ROUND_FOUR" > "$PRIVATE_OUTPUT"
~~~
