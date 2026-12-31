# Predictive student restart evidence

`state_trace.verify(out, start=start, stop=stop, end=end, cursor_pin=cursor_pin)` returns the canonical JSON SHA256 of the verified `restart-{start}.json`. Use the physical output directory, the prior accepted step, the allocation's requested stop, its actual credited endpoint and the canonical digest of the prior cursor. Include the returned digest in the allocation history. The caller verifies the model, release, full logs, both boundary checkpoints, actual endpoint and costs separately.

The [restart monitor](../cycle_four/replay.py) always discards two probes. The receipt covers only the credited updates matching those probes. A pause after the first update leaves one comparison. A request with only one update remaining compares both probes to that same update and credits it once. The 15,936 × 16 alignment update at 8,834 has its own geometry.

The validator decodes only the relevant rows from `training.jsonl`. It checks eight entries per comparison and the registered P1, P2, D1 and D2 sample shape. The [sampler](../training/qualification.py) takes up to 16 elements from each weight and both Adam moments, plus the step counter. The [dimension regression](tests/test_restart.py) reconstructs 237 trainable tensors with 200,527,043 elements, including two scalar biases. They contribute 235 × 49 + 2 × 4 = 11,523 sampled values.

The receipt has ordered entries without rank IDs. It contains unsigned scalar differences and a maximum sampled difference. For a recorded scalar b and discrepancy d, the other endpoint has magnitude at most |b| + d. The native scalar tolerance therefore requires d ≤ max(0.00001, 0.002 × (|b| + d)). The check rejects impossible differences and inconsistent exactness flags. A maximum alone cannot reconstruct the elementwise relative test. The original worker enforces that test while both vectors are available.

Run `python -BS -m unittest discover -s state_trace/tests` from `experiments/icml2027` for generated standard-library checks.
