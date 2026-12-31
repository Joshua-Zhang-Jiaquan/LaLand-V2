# Qwen3.5-4B and the retained 200M readers on identical 4K text

F2 improved on 12 of 16 documents between steps 8,834 and 9,728. It still scored worse than Qwen3.5-4B on all 16. The primary F2 minus reference gap was **+0.79135 bits per byte** [0.67485, 0.95970]. A lower value is better. This comparison reuses a small development panel and measures causal language modeling at 4K. It cannot rank long-context capability or control for the models' different training budgets, training data or parameter counts.

[Protocol](DESIGN.md) · [Step 8,834](../shared_text/paired-8834.json) · [Current aggregate](paired-9728.json) · [Larger 16K panel](../window_gain/evidence/ordinary-9728.json)

## What changed after another 937,426,944 positions per reader?

The starting checkpoint has 4,631,290,880 positions. The retained endpoint has 5,568,717,824. The reference is fixed. The change in the reader's gap equals its change in bits per byte. The uncertainty intervals for change pair each document with itself across steps. The pointer-disabled column is evaluated on the same hidden states.

| Reader | Step 9,728 | Pointer disabled | Gap to Qwen3.5-4B | Change in gap from step 8,834 [95%] |
|---|---:|---:|---:|---:|
| F1 | 1.35305 | 1.50463 | +0.78857 | −0.03661 [−0.07560, −0.01608] |
| F2 | 1.35583 | 1.46462 | +0.79135 | −0.03735 [−0.07363, −0.00755] |
| H1 | 1.41226 | 1.53563 | +0.84778 | −0.04034 [−0.08422, −0.01360] |
| H2 | 1.43951 | 1.56662 | +0.87503 | −0.03220 [−0.07036, −0.00987] |
| Qwen3.5-4B | 0.56448 | — | 0 | fixed |

F2 minus F1 was +0.00278 [−0.01042, +0.03115]. The same contrast without the pointer was −0.04000 [−0.14668, −0.00229]. F2's off-minus-live advantage fell from 0.12813 to 0.10879, a change of −0.01934 [−0.05500, −0.00426]. Its pointer-disabled loss improved by 0.05669 and the enabled loss by 0.03735. The pointer still helped on all 16 documents. Removing it after training does not isolate its effect on learning. Separate comparisons on the 16K panel have different examples and denominators.

## Measurement and recovery

Both audited tokenizers agree on the frozen prefix, suffix and joined text. The target is the final 256 of 4,096 tokens for each document. The 15,312 target bytes cover four documents per domain. Within each domain divide summed bits by summed bytes. Give each domain one quarter of the total weight. Repeat the ratio calculation within each of 10,000 draws of complete documents stratified by domain at seed 42. Intervals are percentile intervals conditional on this panel and one training seed.

Use the [original offline setup](../shared_text/README.md) on one CPU thread with unchanged checkpoint sidecars. The protected archive already contains the verified reference and step-8,834 scores. Keep model files, scoring rows and case metadata private. Use the last receipt for each reader when replaying an interrupted prefix.

```bash
args=(--pilot "$PILOT" --primary "$PRIMARY" --base "$BASE")
receipts=()
for arm in F1 F2 H1 H2
do
    folder="$PRIVATE/shared-$arm-9728"
    python -B -m shared_interruption.score "${args[@]}" --arm "$arm" --private "$folder" \
        --root "$ROUND" > "$folder.json"
    pin=$(python -BS -c 'import json,sys;print(json.load(open(sys.argv[1]))["receipt"])' "$folder.json")
    python -B -m shared_interruption.score "${args[@]}" --arm "$arm" --private "$folder" \
        --receipt "$pin" > "$folder.replay.json"
    cmp "$folder.json" "$folder.replay.json"
    receipts+=("$pin")
done
python -B -m shared_interruption.paired "${args[@]}" --archive "$PRIVATE" \
    --receipts "${receipts[@]}" > paired.json
cmp paired.json shared_interruption/paired-9728.json
```

The four per-reader replays and two aggregate runs matched byte for byte. Replaying the trusted archives also reproduced the earlier paired estimates. The reference was reused. There was no additional Qwen inference. The aggregation digest is `c6a9436941e478c3ffc02cf7dc67620b8566f0f8c6ab824e546f2ec8f73b4c76`.
