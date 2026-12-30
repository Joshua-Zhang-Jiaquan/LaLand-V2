# A paired check on normalization precision in the frequency intervention

## Stopped comparison

The first [guarded-neural study](../guarded_neural/DESIGN.md) used source `b0569518a485cb37ae3257ebd09abd4fe5f68298fa67d99a6db09f57f5b441fc`. Its sparse computation uses the deployment path's FP32 cross-entropy. Its independent dense computation normalizes the same logits in FP64. The first document pair failed the registered absolute agreement threshold of 0.00005 nats before any complete unit was saved. The study remains failed.

A diagnostic reused only the first approved pair at both lengths. The largest native discrepancy was 0.0001389692 at 4K and 0.0001447543 at 16K. At each length 15 of 16 blocks exceeded the limit on at least one active position. The maxima matched those on the **neural comparator alone**. Document sums from the native path still agreed with the frozen text packet. Replacing just the base cross-entropy in the sparse computation by FP64 reduced the largest difference to 1.78 × 10⁻¹⁵ nats at both lengths. This motivated a separate study. Its rules precede any further document pairs.

## Paired replay

Use the original model, data order, clean prefixes, slot masks, historical references, readers, counts, negative control, gate, 10,000 draws, comparisons and boundaries. Start from zero under a new source identity. Run the neural model once per active prediction. For the extra ID mixture, retain the exact FP32-derived score in one arm and compute a second set of losses from the same logits with FP64 cross-entropy. Preserve the original inactive 224 slots per document identically in all arms. Both variants apply the same sparse FP64 address arithmetic. The wide calculation does not change the network or its existing trained pointer.

Compute each target probability again by explicit FP64 vocabulary normalization and scatter of all address weights. Retain its top ID and enforce the same 1e−11 probability-mass check. Require FP64 sparse and dense losses within 1e−10 nats per cell. At every active slot also check a pointwise bound for native loss. For retained mass a in [0.5, 1] and target copy mass b ≥ 0, the loss as a function of neural NLL x is

```
f(x) = −log(a exp(−x) + b)
0 ≤ f′(x) = a exp(−x) / (a exp(−x) + b) ≤ 1.
```

Consequently the discrepancy between native sparse and dense FP64 loss can exceed the corresponding neural normalization discrepancy by at most 1e−10 for numerical roundoff. Reject any breach. Report the actual maxima and the original 0.00005-nat failure counts separately by length, including a reproduction of the diagnostic on the first pair. Keep the native and original-mixture document checks at 1e−7. Do not replace a failed native comparison with the wider one.

Recompute all 64 contrasts and intervals per precision using the independent direct-index procedure. Require the same decision at both precisions for either development finding. An affirmative result on frequency requires the two 16K upper endpoints versus original and shuffled counts to be negative at both precisions. Further generation work also requires the pre-existing 0.001 limit versus neural and top-token conditions. Report both outcomes on disagreement. This study concerns the protected neural route only. No screen, confirmation, standalone long-context test or training change is authorized.
