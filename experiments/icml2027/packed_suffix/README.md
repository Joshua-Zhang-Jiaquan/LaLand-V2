# Batch the causal mask positions in the evaluator

For each suffix of a masked-block model, compute the prefix, retrieval, corrected bank and latent state once, exactly as in the [serial reader](../evaluation/development.py). Hold those tensors fixed while scoring all 32 possible visible prefixes of each block. The scorer keeps the all-masked call separate to preserve its loss and background diagnostics.

For k from 1 through 31 the decoder sees positions strictly before k and masks positions k through 31. The corresponding time input is 4 − floor(k/8). Batch replicas along the independent example axis in tiles of up to 31. Keep just hidden slot k of each replica. The final gathered hidden tensor is indexed by original row, block and slot. Its vocabulary and pointer projections therefore use the original slot offset and immutable selected pages, including repeated IDs. The output projection remains chunked in groups of at most 64 targets. Nothing is generated or written to the prefix.

Tile width eight reduces decoder calls from 32 to five and width 31 reduces them to two. The decoder still processes all 32 noisy inputs per block. Additional temporary bank copies, activations and different GEMM shapes can increase memory or change rounding. Call count is not a throughput result. This path is isolated from training, selection and released scores.

```sh
python -m pytest --import-mode=importlib -q experiments/icml2027/packed_suffix
```

The 36 CPU checks cover synthetic FP32 and BF16 examples, per-token loss and correctness against a direct serial oracle, repeated IDs, lexical and learned routing, state variants, active and disabled copy logits, and causal isolation under changes to target and future tokens. The scorer rejects AR, training mode and invalid sequence shapes. Hardware parity and performance require separate verification.
