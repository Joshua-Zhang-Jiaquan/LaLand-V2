# A late gain from rejecting weak remote addresses

The [registered](DESIGN.md) F2 primary contrast at step 8,834 favors the cued selector by **0.007580 nats per target** on the fresh development panel. The paired 95% interval is [0.000257, 0.013993]. Of 236 documents, loss improved on 127, worsened on 79 and stayed equal on 30. All four domain means were favorable. The interval is marginal, conditions on one training seed, and the panel was previously used for related work. Independent confirmation remains necessary.

Each row scores the final 256 targets of the same 236 documents. Positive gains mean lower loss after modifying the addresses. In the pointer-off column both control and candidate use only the vocabulary decoder with their own addresses and sparse/background features.

| Reader and step | Gain vs full native [95%] | Gain vs full native, pointer off | Gain vs cropped 4K [95%] |
|---|---:|---:|---:|
| [F2 2,048](evidence/bothgates-F2-2048.json) | 0.008787 [−0.002176, 0.018851] | 0.000301 | 0.008653 [0.001539, 0.016765] |
| [F1 8,834](evidence/bothgates-F1-8834.json) | 0.007074 [−0.000029, 0.013198] | 0.002733 | 0.001900 [−0.002105, 0.006236] |
| [F2 8,834](evidence/bothgates-F2-8834.json) | 0.007580 [0.000257, 0.013993] | 0.002532 | 0.001763 [−0.001857, 0.005652] |

The gate left 1,027 local pairs and 148 accepted remote pairs intact. It redirected 713 of 1,888 blocks. Late F2 scored 4.00242 nats compared with 4.01000 for the unchanged CPU reader and 4.00418 with only 4K. The full-window CPU/GPU mean disagreement was −0.000304 nats. The largest absolute document-level difference was 0.005208. The paired contrasts always compare CPU conditions. They reproduce from protected per-document records byte for byte.

With copying disabled at the late checkpoint, F2 still gained 0.002532 [0.001201, 0.003980] over the native reader. Compared with the cropped input its pointer-disabled loss **worsened** by 0.001791 [0.000355, 0.003296]. Additional memory in the long writer remains a concern.

The four-token suffix control did better on ordinary text. Allowing the longer cue cost F2 0.002612 [0.000168, 0.005994] versus this control. However, [the shorter rule lost all previously covered arithmetic questions](README.md). The cues did not fix missing two-hop evidence. Neither rule is ready to replace the registered reader.

## Does a second attention read help this gate?

The [exploratory interaction](evidence/interaction-8834.json) pairs the two late readers on identical documents and identical address decisions. F2 gained only 0.000507 more than F1 over their native readers [−0.000959, 0.001984]. F2's absolute advantage with the cued gate is 0.007297 [−0.001602, 0.016002]. The data do not distinguish the effect of the extra read on this intervention. All 10,000 draws use the same document indices within each domain. These two trained readers are separate fits.

To reproduce after the [direct comparisons](README.md), run from the experiment directory with one thread. Each output directory must contain all 236 original documents and its binding. The verifier replays both protected receipts and checks the source commitments before computing the interaction.

```sh
python -B -m cued_gate.paired --root "$ROUND_FOUR" --pilot "$PILOT" \
  --f1 "$F1_PRIVATE" --f2 "$F2_PRIVATE"
```
