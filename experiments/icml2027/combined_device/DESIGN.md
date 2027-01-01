# Do teacher capture and row refresh improve a complete D2 update?

[Isolated comparisons](../reuse_summary/TABLES.md) · [Prior update](../graph_device/TABLES.md) · [Account at registration](../reuse_account/TABLES.md)

## Question and fixed scope

The isolated teacher extraction took 562.85 ms per row with graph capture and 1,499.95 ms with native execution. Decoder refresh took 2,778.82 ms versus 2,825.58 ms with the existing graph. Each won all 16 paired windows against its reference. Test the two changes together on complete updates. This design cannot estimate their independent effects on the complete training step.

Use the same fresh frozen teacher, initial student and optimizer, strict deterministic settings, seed 42, 16 generated rows of 131,072 positions per update, 4,096-position segments and one eight-H100 node. Use the same training objective, vocab path, evidence, gradient clipping and AdamW. Keep two rows per rank in the same order. Only the last row synchronizes gradients. No real training input, prior learned weights, pilot state, evaluation labels or sealed data. No training credit or advancement of the four completed runs.

The two diagnostics require separate admission on the original pool at priority 4, one attempt each with no automatic retries. Reconcile every prior closure, the four terminal 10B receipts, all pending work, capacity, time limits, billing project, campaign and phase room before launch. Keep the temporary QR7 allotment and transfer reservation separate. Respect their expiry. Require a fresh verified build and operating checkout. Respect all pauses and the standalone 524K hold. Charge the allocation in full even if it fails.

## Arithmetic before timing

Reserve up to 30 minutes (four H100-hours). The control uses the existing decoder graph, unchanged teacher and original vocabulary. The candidate retains the decoder graph and refreshes its BF16 projections once per row from the current FP32 masters. It also reuses a captured graph on 31 continuation cuts of each teacher row, keeping the initial cut eager. Every row begins with fresh state. Count 64 initial, 64 reused and 64 derivative calls per rank per update. On the candidate verify 224 projection refreshes, two initial teacher cuts and 62 continuation replays. Rebuild all sessions on a fresh model or restore.

Run CPU unit tests and two-rank Gloo witnesses first. The tiny 256-position CPU teacher uses native extraction. The separate multi-cut teacher rehearsal covers staging. Only CUDA can test graph capture and device arithmetic.

Follow the [strict six-update protocol](../stable_device/DESIGN.md). During arithmetic verify each actual teacher target tensor against separately computed native targets before use. Check the same generated input digests and RNG states. Compare all gradient inventories, synchronized gradients before and after clipping, scalar metrics, weights, optimizer states and restart results. Require all five comparisons to pass exactly. Reconcile every numerical update with the prior graph candidate. Report failures even if the allocation exits cleanly. A partial or inexact result blocks timing.

## Independent rate measurement

Only for an exact result, reserve up to 120 minutes (16 H100-hours) on the **same immutable release**. Use the [original timing protocol](../sustained_protocol/README.md), with 20 warmup and 100 measured updates. Use the verified combined path without duplicating target generation for audits. Keep all ordinary checks, counters, allocation measurements, initial construction, coarse warmup section clocks, and state digests at steps 1, 2 and 120. Compare all available input and metric records with the previous graph timing. Any mismatch invalidates the efficiency comparison. Keep full synchronized and wall rates, memory, clock variation and change from the [137,633 positions/s reference](../graph_device/TABLES.md).

Within-job intervals do not capture between-node variation. The optimistic common rate for billing alone across the 131K and 262K stages is 169,454 positions/s. Verify the 262K cost, all other student rates, actual booking room and aggregate training-hour constraint independently. One generated 131K result cannot qualify a full run or establish better language modeling.
