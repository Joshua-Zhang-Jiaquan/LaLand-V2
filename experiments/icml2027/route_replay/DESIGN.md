# Reuse lexical choices during streamed training replay

The [fixed selector](../architecture/lexical.py) scores only clean prefix IDs. The [streamed training path](../architecture/network.py) rebuilds its posting table and reranks candidates during checkpoint replay. Test whether a single preparation of all row shortlists can remove that repeated work. This is an isolated synthetic CPU experiment. No changes to a worker, screen, release, policy, admission decision or optimizer are authorized.

## Intervention

For one aligned clean training row at a time, invoke the original lexical selector on at most 4,096 positions per tile. Within each tile preserve predecessor ordering, recency exclusion, duplicate handling and causal fallback. Use one dense int32 view of the prefix available through the tile. Carry only the newest posting table between tiles. Retain the ordered first 16 candidates in signed 16-bit storage per 32-token block. There are at most 32,768 pages, and −1 represents padding. Release the table before the neural forward. Reuse the shortlist only for that row and its backward replays, casting it to long at the call site.

Compare with the native selector and its ordinary binary archive on the same cuts. Keep the model, differentiable K/V reads, raw IDs for the learned pointer, loss normalization and exact choice of the first two older pages unchanged. Never accept candidate IDs from a caller. The treatment is inapplicable to learned routers, live decoding, routing diagnostics and packed training.

## Checks before interpreting cost

1. Independently reconstruct posting lists and all 16 ranks on short artificial rows. Include duplicates, hash collisions, tied scores, empty histories, partial final tiles and changes to arbitrary future IDs. A query at a block boundary must be unaffected by all tokens from that boundary onward.
2. Compare all ranks on rows of 16,384, 65,536, 131,072, 262,144 and 524,288 positions. Use both mixed IDs and a repetitive low-cardinality stream. Test two native segment sizes, 2,048 and 4,096. Include the final block, including IDs near the capacity limit. Record exact differences and retained bytes. Report these as synthetic selector tests only.
3. On small generated models compare training losses, gradients and optimizer state. Cover masked and causal outputs, a state loop, segments with nested checkpoint replay, BF16 autocast and an accumulation with two CPU ranks. Check scope cleanup, failure paths and identity of the clean row. Any unresolved discrepancy blocks a recommendation to profile for training.

## Cost measurement

Use one CPU thread. Compare the selector work for a forward followed by one full reverse sweep over the same segment inputs. Each baseline replay starts with its actual saved prefix. The treatment includes preparation, forward reads and reverse reads. Use a separate three-sweep measurement for rows above 65,536 positions with the 4,096-position segment. This adds a full forward replay to illustrate the extra checkpoint level. Report theoretical sweeps separately from measured counts on model updates. Neither schedule models all autograd early exits.

Measure process time on both generated streams. Warm up each path, run each order twice, report the per-cell median time of each path and the paired ratios. Repeat in a fresh process. Report costs and storage for both paths, including traffic to build the plan and the size of retained posting tensors. Treat a lower measured selector cost with correct results as motivation for a hardware profile only. No inference speed, end-to-end training throughput, H100 memory, retrieval accuracy or long-context model claim follows.
