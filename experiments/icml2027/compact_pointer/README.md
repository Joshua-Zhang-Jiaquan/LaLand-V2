# Compact alternate pointer

This generated CPU reference changes the alternate address only. In the same single-threaded inference and autocast context as the original flat F1 or F2 read, use the complete primary `Address`, archived carry and `pointer_posterior.network.trace` outputs from one call to `prepare`. Supply both ordered page pairs in full-history coordinates.

```python
from compact_pointer import rebuild

positions = offset // 16 + 2 * torch.arange(global_ids.size(1))
second = rebuild(net, carry, global_ids, recent_ids, bank[5], streams, positions=positions)
```

Here `offset` counts tokens before the scored suffix. The caller verifies the primary pair against the original bank and the provenance of the alternate pages. The helper checks absolute positions before compacting. It accepts only distinct historical pages strictly older than the preceding page, with every slot valid and both archives intact. Identical pairs reuse the primary address. Changed pairs use the original row, query and gate logits even when only the order changes. The returned address shares the original valid mask and recent tokens. Treat both as immutable.

The reader's historical pointer bias uses raw content scores before the attention softmax. It discards the latest page. Both key projections and RMS normalization act independently per token. The alternate path can therefore omit that page and compute only the 32 historical slots in each changed block. The original writer, decoder hidden state, linear state and vocabulary scores stay fixed. The caller still computes alternate alignment and pointer terms as needed.

For `N` total blocks and `M` changed blocks, a full alternate rebuild projects `48N` reader tokens and `32N` copy tokens. This implementation projects `32M` tokens in each layer and indexes `2M` pages in each of the value and ID archives. It still scans chunk boundaries and clones the full output IDs, keys and biases on any change. These are logical work counts. End-to-end speed and larger model numerical agreement remain unmeasured.

Run from `experiments/icml2027` with generated tiny parameters only.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=.:../hl-block200:../.. python -B -m unittest discover -s compact_pointer/tests -v
```

Tests trace actual indexed rows and projection sizes, then compare with `pointer_posterior.network.rebuild` in FP32 and CPU BF16 autocast. Unchanged terms must match exactly. Floating-point comparisons on changed blocks allow `atol=2e-6` and `rtol=1e-5` because compacted matrix shapes may select different kernels. No worker or scoring path imports this prototype.
