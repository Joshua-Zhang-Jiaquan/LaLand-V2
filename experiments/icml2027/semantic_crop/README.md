# A short neural memory with longer lexical evidence

[Crossed experiment](../crossed_history/DESIGN.md) · [Column mapping](../local_addresses/README.md) · [Reader checks](../history_profile/README.md)

A word last used before the neural crop is still eligible for a lexical forecast. It gets zero semantic probability when it has no neural key in the crop. Dropping that word from the long dictionary would change both mechanisms. Adding a dummy vector would create a spurious key.

The public adapter takes the frozen reader operations as an argument `t` and has no global data or model access. After verifying the earlier score records, use the [short neural capture](../crossed_capture/README.md) and long lexical observations as follows.

```python
from semantic_crop import assemble, build, evidence, memory

h = assemble(short_bits)
row, ids, distribution, probabilities = build(t, parent, h, profiles, matrices)
context, opportunities = evidence(t, parent, h, ids, "val", bundle, matrices)
work = memory(len(h))
```

1. `parent` holds the full lexical forecast including `x`, `ordinal`, `r`, `parent`, `escape` and `gold`. The original shared lexical scorer produces this record. All native probabilities in it use the short model. `matrices` supplies the frozen input projection, shortlist projection, membership flags and vocabulary table. The caller verifies the ordered checkpoint, source and model identities.
2. Compute dot and confidence-adjusted logits only for local semantic keys. Form the first semantic distribution on the local vocabulary. Lift it to the long dictionary and mix 20% of this distribution with the original parent for the candidate choice. Keep the original 62 possible word slots and two residual groups. Map each selected word back to a local column if already visible. Absent words keep their global slots in the parent and receive empty semantic histories.
3. Check both the dot and ratio group masses against a separate sum of the visible word probabilities. The two sums may differ at the last rounding bit. Keep the original conditional history, projection and fit features.
4. Measure lexical diversity on the long context. Compute semantic opportunities among local past positions. These positions hold global word IDs so comparisons against the long candidate list are valid. The current query has no eligible write of its own.
5. Pass the row and evidence to the original scorer with its frozen model choices and residual corrections. Replacing `build` and `evidence` on a private record avoids modifying the model or changing another process. All trained coefficients and inputs remain outside the repository.

The alignment reference calls `assemble(short_bits, earlier_bits)` with 12,288 earlier BF16 states from the full causal pass. For the placebo set `rotate=True`. Both require historical neural computation. The local path only calls `assemble(short_bits)`. It still needs access to the older IDs and their lexical index.

## Similarity accounting

| Quantity per text | Last 4K keys | All 16K keys |
|---|---:|---:|
| BF16 states | 5 MiB | 20 MiB |
| Expanded FP32 states | 10 MiB | 40 MiB |
| Dot products in address matrix | 1,056,768 | 4,227,072 |
| Dot products in opportunities | 1,048,576 | 4,194,304 |
| Scalar multiply-accumulates in these products | 1,347,420,160 | 5,389,680,640 |

The address path uses 258 rows, including two for lagged features. The opportunity path uses 256 rows across eight chunks. Each dot uses 640 coordinates. The array sizes apply to separate buffers. No peak memory or latency reduction is assumed. None of these counts includes projections, vocabulary work, lexical observations, fitting or autoregressive execution.

## Checks

The generated fixtures check disjoint vocabularies, scatter and grouping, masked columns and the IDs used for semantic opportunities. With the archived inputs, the private remapping matched the reference on document zero at both aligned widths, including the candidate identities, intermediate features, distributions, lexical evidence and 13 original scoring outputs per width. The underlying 64-document crossed evaluation requires separate captures and controls.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s semantic_crop/tests -v
```
