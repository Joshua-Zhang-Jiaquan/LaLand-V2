# Development experiment register

The [plan](../../../PLAN.md) permits 38 paired screens, including the six legacy objectives. Each new screen starts fresh with seed 42, uses the same 268,435,456 training positions, and stops after update 512. The optimizer follows the full 10B schedule. There are no random restarts to improve a score. Failed jobs and their GPU hours remain in the ledger. A matching successful control can serve more than one contrast.

## Register

| Slots | Changed quantities | Comparisons |
|---|---|---|
| 01–06 | Answer and router normalization, linked weight | [Six legacy recipes](../README.md) including the original relative weights |
| 07–08 | Direct evidence supervision and a learned pointer | Compare 07 against the winning legacy objective as a system change. Compare 08 against 07 for copying. |
| 08–11 | Additive, forget, write, both | Cross forget and write with count adjustment enabled. |
| 12–13 | Turn count adjustment off for additive and both gates | Pair with 08 and 11 to measure interaction. |
| 14–17 | Indexed, recent-only, no historical pair, lexical | Compare with exhaustive 08. Compare 16 with headless 07. Report differences in supervision. |
| 18–20 | Direct subtraction, no correction, evicted-only background | Compare with surviving removal in 08. Full additive subtraction is legal. Eviction also restricts retrieval. |
| 21–24 | Two deterministic updates or two continuous latent denoising updates, local or persistent | One prefix read, no repeated page selection. The teacher is used in training only. |
| 25–30 | Hierarchy, token diffusion and state updates | These six slots plus the selected anchor and 21 form the full eight conditions. |
| 31–33 | One or four tied updates and two untied updates | Pair with 21. Eight updates are extrapolation with frozen weights. |
| 34–38 | Dense, windowed, linear, sparse, hybrid | Standard single-pass causal controls with matched parameter count. |

The [recipe generator](matrix.py) defines every changed field. It cannot submit jobs. Each implementation must pass the materialization check. The lexical slot uses a bounded prefix-only route. The source of annotations, the teacher digest, stored positions, implementation hashes and hardware receipts must be available for review. The learned pointer starts from a 1% probability and reads only selected pages. Giving it a correct page is an intervention.

## Decision order

1. Verify the six endpoint checkpoints, committed source, paired development identities and per-domain 4K masked CE. Keep only arms within 2% of a0r0 in every domain. Order by higher net recovery, lower linked first-token NLL and lower block-start NLL in that order. Report both mean main effects, the difference in differences and the two higher weights with 10,000 domain-stratified paired draws. A selected objective can still fail retrieval.
2. Start 07, 08, 14 and 17 first. Inspect the frozen head-on, head-off, rank and source-position controls. Keep the same learned routes and loss for the matched copy comparison. The lexical router and recent-only controls have no trained routing coefficients. Steps 09–13 and 18–20 hold the pointer and exhaustive base fixed to isolate memory changes.
3. Select a common architecture for the state and decoding factorial with [anchor.py](anchor.py). Compare 14 and 17 to 08 on the same 256 suffixes and 40 single-key probes. Require a safe 100-update profile, all eight replay checks, and at most 2% regression on each domain's short causal NLL and masked CE. Among eligible bounded routes maximize net exact, then minimize causal loss on the 512 linked answers and on the 256 text suffixes, then maximize throughput. If neither qualifies, the exhaustive anchor is limited to diagnosis. Include the first-rank, shifted and related-key failures in the analysis. Selection by development score is exploratory.
4. The 21–33 factorial preserves the chosen anchor, including supervision and correction. The teacher for 23 and 24 is the training-only 67,108,864-position model from the 1% normalized objective, pinned by SHA-256. Count its forward cost and production cost, including its preparation, in comparisons. H/L and token diffusion can each be dropped. At least one iterative state candidate must compete against the strongest single pass.
5. Extend at most four verified recipes from their own checkpoints to 2,048 updates. Reuse the exact release. Compare learning at equal positions and matched GPU-hours. Retain failed candidates as negative results. A strong short score cannot unlock unverified long stages. The [stage and confirmation gates](../../../PLAN.md#validation) require a separate decision. Development evidence cannot authorize a final comparison or a claim.

## Reproduction

Use the import path and private store from the [operations instructions](../README.md). Each directory below is a fresh private result. These commands only inspect completed records and generate candidate files.

```sh
python -m analysis_dev.objectives --private "$PRIVATE" --out "$REPORTS/objective"
python -m campaign.matrix --objectives "$REPORTS/objective/objectives.json" \
  --out "$REPORTS/components" --labels 07-evidence 08-pointer 14-index
python -m campaign.anchor --reports "$REPORTS/arms" --out "$REPORTS/anchor.json"
```

Before a hardware run, verify the release and the full meta-device parameter count. A single worker uses 8 H100s. The admission controller checks the shared limit and the number of distinct arms under one lock. The posterior analyses do not create or restart any jobs. At each new width require restore, replay, a 20-update warmup and 100 synchronized measured updates. Report mean GPU activity and board memory in that window separately from whole-job means. Keep 96.8% peak board use as the maximum for promotion. Packed policy choices are shape estimates until measured. The 1B fallback uses a conservative explicit activation policy, subject to fresh qualification.

### Recreate the dependent experiments

The [development decision](../../../results/icml2027/screens/anchor.json) selected the lexical prefix router. The [frozen manifest](../../../results/icml2027/screens/recurrent.json) binds the 13 dependent recipes to the earlier objective. Rebuild these locally after rechecking the three screen reports.

```sh
python -m campaign.matrix --objectives "$REPORTS/objective/objectives.json" \
    --anchor 17-lexical --out "$REPORTS/recurrent" --labels \
    21-local 22-persistent 23-latent 24-latent-persistent 25-hl-ar 26-hl-ar-loop \
    27-flat 28-flat-loop 29-flat-ar 30-flat-ar-loop 31-one 32-four 33-untied
```

All use the same bounded lexical read and the same loss weights where applicable. The latent variants add a teacher, whose inference time is on the worker clock and whose preparation is charged separately. No result from a modified query, reversed page order, supplied evidence or frozen alternative reader enters this decision. See the [cost and exposure protocol](../finalist_dev/README.md) before any extension. Keep the 512-step records separate from continuation outputs.
