# Address order changes which version F2 copies

[Study design](DESIGN.md) · [Training exposure](evidence/training.json) · [Prefix-only route check](evidence/routes.json) · [Frozen F2 readout](evidence/f2-step-2048.json)

At step 2,048 the flat corrected model had both records available on all 40 distinct revision prompts. Changing only the order presented to the reader changed the selected version on 19 of them. A new page order requires recomputing the read, including any position-dependent mixing and state correction. This experiment cannot attribute the effect to a particular layer.

| Order | Latest exact | Stale exact | Correct minus native | Paired 95% interval |
|---|---:|---:|---:|---:|
| Native | 22/40 | 18/40 | — | — |
| Newer first | 28/40 | 12/40 | +15.0 pp | [+5.0, +27.5] |
| Older first | 9/40 | 31/40 | −32.5 pp | [−47.5, −20.0] |

Original CPU BF16 outcomes matched the GPU report on every exact and stale decision. The native order already put the newer version first on 28 of 40 examples. Reordering the other 12 recovered four English and two Chinese replies without losing any. Comparing the two forced orders directly gave 19 gains, zero reversals and a difference of 47.5 percentage points [32.5, 62.5]. The revised prompt explicitly asks for the later version. Recency would be an unsafe general rule for other questions.

## Side effects

On the three training packets the newer-first rule increased the number of updates with the latest answer page ranked first from 5,518 to 6,974 of 7,344. It gained 1,518 and lost 62, with the set of selected pages unchanged. The first-position count on other tasks can decline. These are address counts and do not predict generation success on their own.

The original, evidence-removed and unrelated direct prompts never triggered the swap rule. It applied on 123 of 1,888 ordinary blocks in 80 of 236 documents. Newer first reduced mean NLL by 0.0000054 nats per token [−0.0000708, +0.0000827] over all 60,416 targets. The corresponding pointer-disabled change was −0.0000050 [−0.0000236, +0.0000122]. These intervals do not establish a benefit or equivalence. The development set is reused and the bootstrap conditions on one training seed.

See [the separate four-reader comparison](../revision_transfer/README.md) and [the linked order intervention](../revision_intervention/DESIGN.md) for the next test.

## Reproduce

Run in the research environment with one CPU thread. The private directory must be new or accompanied by the last printed response receipt. The answer and language records stay private.

```sh
python -B -m revision_order --root "$ROUND_FOUR" --pilot "$PILOT" --private "$PRIVATE" > order.json
python -B -m revision_order --root "$ROUND_FOUR" --pilot "$PILOT" --private "$PRIVATE" \
  --receipt "$RECEIPT" --replay > replay.json
cmp order.json replay.json
```

The successful replay matched the committed aggregate byte for byte. No production policy changes were made.
