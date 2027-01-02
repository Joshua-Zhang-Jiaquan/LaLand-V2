# Residual words absent from the semantic store

## Protocol amendment on January 2

The [initial protocol](DESIGN.md) fixes 21 forecasts and 12 contrasts. A first execution on text zero stopped at the lexical remainder features before either crossed contextual forecast was produced. The full-history implementation assumed every already-observed word had a positive semantic probability. A 4K semantic crop can leave words in the 16K lexical remainder with zero probability under **both** semantic addresses. The feature `confidence.gate` then divides zero by zero. The full executor correctly rejected the nonfinite input. No crossed contextual results or development comparison informed this amendment. The aligned scores, query intervention and 4K-to-16K calibrated lookup were already known.

## Clarification before the new forward pass

Let q be the probability from the confidence-weighted address and d the probability from the dot-product address. Preserve **q / (q + d)** exactly wherever the semantic history contains that word. This feature is used by the selected residual reranker. The frozen coefficient is 0.1194233705 before feature quantization is accounted for. It is separate from the query count and from the gate in the base network.

Use the [support check](../semantic_crop/gate.py) on the remainder words for each forecast. At zero-based suffix row j the current position is 16,128 + j. Subtract the causal recency to recover the latest prior position. For the two short-key paths RL and AL require both zero masks to coincide exactly with a latest prior position in [0, 12,288). Check the full-key paths with cutoff zero. Reject any disagreement, missing lexical support, future occurrence, nonfinite input or single-address zero. Compare a full-width control with the untouched feature builder and require identical outputs. Keep old-only words eligible in the lexical reader. Their dot and confidence address masses remain exactly zero.

Where both addresses are absent, set **only the share feature to 1/2**. Interchanging the names of the two addresses leaves this value unchanged. The quantizer maps it to 10 before the existing factor of 0.05. Keep the trained residual normalization, all other features including their existing log floors, and every coefficient. A midpoint does not turn the correction off. The normalization may also move probabilities of supported words. The local version is an explicitly adapted reader.

## Sensitivity and disclosure

1. Before reducing development results, score RL and AL with 0, 1/2 and 1 at the missing positions. Keep all other paths identical. Repeat the prefix checks under all three values. Verify the candidate set and residual membership remain fixed. Report the number and starting probability mass of affected remainder entries.
2. Use 1/2 for the primary analysis. Recompute the twelve-effect family with each endpoint and report any change to the five decisions, loss or greedy accuracy. Treat the endpoint results as sensitivity checks with the full family recomputed separately. Do not choose a convention based on its performance or make a new discovery claim from the endpoints.
3. Withhold a claim of robustness if a decision changes across the three conventions. The endpoints need not bound intermediate outcomes. The checks concern the missing feature only. They do not identify a representation learned with cropped training or a fully disabled remainder correction.

The frozen upstream files have SHA-256 digests `9e240008e663a4cdcbcef12b7a5db6c17628fe1bdcdbc408e5c74ebd0457fcf1` for the feature builder, `467f1f643130e2ff07ae420b616394f1896de17071e8a207f6e25bebedd08769` for the conditional reranker, and `2d2488982dd06ba38507d768f769bd078e9ae4a864baf26850dacbc56de6dcbe` for the selected weight record. Replace the single division in a private local copy of the feature function. At the feature slice use `share(q, d, parent, ages, rows, length=len(obs["x"]), width=semantic_width, suffix=len(base), missing=value)[0]`. Do not modify the upstream files or the pretrained parameters.
