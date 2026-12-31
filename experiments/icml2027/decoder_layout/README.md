# One causal mask per cycle-four segment

The [original decoder](../architecture/decoder.py) recomputes the same validity, triangle, background presence and length adjustment at each causal layer. This isolated experiment uses the current segment's bank to construct them once. Every layer still computes its own learned scale, Q/K/V, exact and linear scores, separate softmax and log normalization, and attention output. The aligned copy channels and residual second read stay on their original paths.

## Invariants

For historical column `j < 48`, the first mask blocks exactly the invalid lanes. For local column `48 + j`, the second mask blocks `j > t` for destination slot `t`. Both masks use the original padding and head order. Their supports are disjoint. One `masked_fill` on their union writes the same negative infinities, with zero derivative on precisely those entries. The zero-background branch and the FP32 logarithm of the adjusted exact-to-background ratio use the original operations. All inputs to this layout are integer counts or validity bits.

The [factory](model.py) binds a private copy of the native AR loop to the proposed layer. The layer checkpoint receives explicit tensors, with no closure over a bank. The segment checkpoint reconstructs the layout on replay. No mask or KV payload survives in a model attribute. The scope resets even if checkpoint replay exits early. Packed segments, evaluation and calls under `no_grad` keep their original decoder. This package has no trainer, scheduler or release integration.

Compare `decoder_layout.model.make(arm, mode, size)` with `stream_c4.make(arm, mode, size)`. Match arm, mode, state dictionary, optimizer, batch and input order. Supported modes are `native`, `cast`, `retain` and `both`. Use `with stream_c4.row_scope(net)` around one streamed training forward and its complete backward in each arm. The cast modes require uncached BF16 autocast in the forward. The default size is `tiny`. The optional `200m` constructor is for separate qualification.

## Logical intermediate traffic

With 4,096 positions, 128 blocks, two KV heads, five query heads per KV head, 32 slots and 80 columns, a layer's FP32 score tensor is 12.5 MiB. The new joint boolean mask is 1.5625 MiB per segment and broadcasts over both KV heads. The table counts one avoided write and one avoided read of the intermediate score tensor per layer on the original forward of two rows on one rank.

| Positions per row | F1 or F2, 28 layers | H1 or H2, 8 layers |
|---:|---:|---:|
| 65,536 | 21.875 GiB | 6.25 GiB |
| 131,072 | 43.75 GiB | 12.5 GiB |
| 262,144 | 87.5 GiB | 25 GiB |
| 524,288 | 175 GiB | 50 GiB |

Reproduce with `decoder_layout.traffic(arm, width)`. These counts exclude building and reading the mask, checkpoint replay and backward. They assume two separate eager masked fills in the reference. Kernel fusion, caching and launch overhead can change the actual cost. No hardware traffic, peak-memory reduction or speedup was measured.

## Generated CPU checks

From `experiments/icml2027` run

```sh
python -BS -m unittest discover -s decoder_layout/tests -p test_source.py -v
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s decoder_layout/tests -v
```

The source check compares both layer bodies after the stated substitutions. The mask test covers every slot, early empty backgrounds, missing historical lanes and both tiny and 200M head counts using only small tensors. A changed suffix tests causal isolation of hidden and alignment channels. The training test compares all four readers and four modes in CPU BF16 autocast. Each pair performs a plain update, an in-memory checkpoint restore and a sparse update with empty chunks, a partial segment and outer group replay. It checks byte equality of outputs, normalized single-row losses, every trainable gradient before and after clipping, updates, AdamW state and the sequence of segment and CE calls.

These fixtures do not establish DDP, fused AdamW or accelerator parity. A future disposable comparison must independently qualify the source, preserve the original 4,096-position segments, 16-segment groups and 256-target tiles, and verify numerical restart and memory headroom before measuring slowest-rank update times, actual traffic and periodic activity.

All six tests passed on one CPU thread. The sixteen reader and mode pairs agreed byte for byte through **32 paired optimizer updates**. This result covers the generated tiny settings only.
