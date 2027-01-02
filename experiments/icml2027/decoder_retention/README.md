# Which D2 activations are worth retaining?

**First test the 28 down projections at 131,072 positions.** They save the most matrix work per byte among the four linear outputs. An entire row plus one staging slot needs 4.512 GiB. The same strategy would need 8.887 GiB at 262K and 17.637 GiB at 524K. All three fit even the 24 GiB reserve scenario in the [tables](TABLES.md). The actual graph engines are restricted to 131K. Longer rows require new bindings, evidence and approval.

This is an offline sizing study. It changes no model, graph, worker or allocation. The most important uncertainty is whether substituting memory copies for already efficient matrix products helps the synchronized update.

## Where the work remains

[Segment replay](../replay_row/__init__.py) saves final hidden and mass outputs. The outer checkpoint rebuilds the other segment inputs and reuses the saved outputs. The [explicit VJP](../decoder_graph/body.py) then runs all 28 layers again before differentiation. [Refresh](../decoder_refresh/__init__.py) shares BF16 projection weights between uses and preserves a distinct FP32 gradient edge on every visit. It still computes all four projection outputs twice.

[Earlier retention studies](../row_retention/README.md) compared nested checkpoints with retaining activations during the backward visit at other model sizes. This question concerns the interval **between** the first graph call and its later derivative. All segment outputs in one row are live before any derivative runs. The next serial row can reuse the cleared storage.

Per layer the down projection maps 2,048 or 1,856 channels to 640. Other projections take 640 inputs. A BF16 product of shape M by N with reduction dimension K costs 2MN bytes and 2MNK counted FLOPs. Saving its output skips one such product. Across all eight ranks, down retention removes 4.13% of the [generated 131K matrix total](../replay_work/MEASURED.md). Every parameter and input derivative still runs. The percentage is independent of rate, occupancy and utilization. Unchanged vocabulary tiles avoid the [observed gradient discrepancy](../state_tile/README.md).

## Whole tapes versus selected outputs

Splitting a captured decoder forward from its derivative requires retaining every tensor the derivative actually consumes. Under the existing [unfused expressions](../decoder_layout/model.py), a subset of the conventional autograd payload for one segment is already 4,544 MiB.

- BF16 inputs to the four projections take 856 MiB. Gate and up share a split storage. That allocation and the SiLU result together take another 1,308 MiB.
- The grouped FP32 query, both feature softmax results and their concatenated scaled feature map take 1,400 MiB. The feature map supplies the derivative with respect to state.
- FP32 exact keys and values take 280 MiB. The 80-wide masked scores for logsumexp and the probabilities for the value product take 700 MiB.

These are distinct logical buffers for this unfused derivative. The count omits RMS, residuals, several attention intermediates, static cut ownership and graph pools. A fused or recomputing derivative can change the inventory. Verify actual live storages by address before capture. Even the subset would need 142 GiB for all 32 segments. In the 16 GiB reserve scenario at most eight fit at 131K. Eight full tapes remove at most 4.05% of global matrix work but can also save nonmatrix kernels. A split graph would require separate address-stable live slots through backward, no overlapping writes and a fallback graph for the other cuts.

## Candidate storage and timing

Use one staging tuple with fixed addresses shared by the initial and derivative graphs. Keep each selected output of the initial graph alive in this tuple. Save it to the row slot after graph replay. Restore the matching slot to the same tuple before its derivative. Each copy reads and writes one payload. With two serial rows the two-copy path moves eight bytes for each byte retained per row. The table assumes the original graph outputs themselves supply staging. Additional packing and scratch would cost extra.

At an illustrative 2 TiB/s of effective combined read and write traffic, the copies cost 3.906 ms per retained GiB per update, or 17.09 ms for down alone. One copy halves that hurdle. Direct per-slot addresses eliminate it in the model. These two alternatives would require further work, for example more captured graphs with different addresses. Changing a Python tensor reference cannot redirect a captured kernel. Extra pools and graph setup may consume the savings. Do not share a pool across graphs with unproven replay order. All paths still read cached values during replay. The copy column isolates staging and does not estimate total HBM traffic or deduct avoided GEMM traffic.

The published graph-only arithmetic and timing peaks are pinned independently. Use the worse per-card value for each of the [two limits](../generated_device/telemetry.py), reserved ≤ 94.7% and estimated board use < 96.8%. Subtract the added decoder and teacher BF16 weight payloads. At wider geometries add growth of [direct K/V boundaries, postings and raw IDs](../stream_geometry/audit.py), the FP32 final hidden and mass cache and an illustrative four BF16 teacher rows for extraction, capture and comparison. Subtract 0, 8, 16 or 24 GiB to test sensitivity to unpriced costs. The 16 GiB scenario is a planning assumption. The earlier peaks exclude some setup work. Teacher captures, actual lifetimes, wider workspaces, allocator fragmentation and distributed overhead need new measurements. Partial slot counts omit the cost of the additional fallback graph.

## Numerical and timing gates for a prototype

1. Preserve the existing checkpoint edges, detached mirror and row-scoped BF16 refresh. Select by actual row lease and cut index from the caller on **both** visits. Pass the index explicitly to the engine. Never infer reverse order from a counter. Guard against duplicate, wrong-row, stale and missing slots. Release on error and rebuild after restore. Keep these buffers out of checkpoints.
2. A detached cached value alone breaks gradients. For each down projection reproduce the native BF16 linear VJP with the identical flattened input, upstream layout, transposed weight convention, rounding and fresh FP32 master gradient. Keep the four input gradients and 197 parameter gradients in their existing order. Check unchanged storage and versions of all masters, payloads and saved outputs. Keep the same final hidden and mass ownership.
3. Compare the reference and candidate on distinct generated inputs and noncontiguous upstream values, varying VJP order in the isolated test. Require byte equality of initial and reconstructed outputs, all gradients, RNG and untouched prior outputs. Check fresh values after AdamW, serialized restore and induced errors. At the row level keep native traversal, both ordinary and sparse rows, no-sync and final-row DDP hooks. Check local and reduced gradients, clipping, weights and moments.
4. Charge setup, copies, guards, peak allocations and teardown. Interleave synchronized one-row comparisons in both orders, including the original graphs and refresh. Require both CUDA events and elapsed time. An isolated win needs the usual strict generated six-update comparison including both restarts, followed separately by the 20+100 matched timing check. No speed, training credit or language conclusion follows from these counts.

## Reproduction

From `experiments/icml2027`, use the standard library only.

```sh
ulimit -v 170000
python -BS -m unittest discover -s decoder_retention/tests -v
python -BS -m decoder_retention | cmp - decoder_retention/TABLES.md
```
