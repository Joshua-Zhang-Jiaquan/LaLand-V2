# A conditional correction did not improve on the original feedback state

**Decision. Stop before development.** On 128 early training documents, W lost 0.000092 nats per target relative to D. The paired 95% interval for D minus W was [−0.000261, 0.000083]. This failed the [predefined primary condition](DESIGN.md). No development outcome was computed for W. The lexical rule used here conditions the pointer logit while keeping the selected pages fixed. The separate [address repair](../cued_65/README.md) substitutes a pair of pages and changes the encoded evidence supplied to the decoder.

The [training-only replay](evidence/training-2048.json) reused all 256 fitting documents and the original seed-42 step-2,048 F2 checkpoint. The early packet contains 1,024 scored blocks. There were 328 blocks with remote addresses, of which 304 lacked a sufficient lexical match. W added a four-parameter adjustment only in those 304 blocks. For all blocks together, the frozen D scored 5.457966 nats and W scored 5.458058 on 16K. Parent model training had already seen both packets. These are diagnostics on training material.

| Reference minus W | Nats per target [95% interval] |
|---|---:|
| Original A | 0.004707 [0.002895, 0.006690] |
| Frozen feedback D | −0.000092 [−0.000261, 0.000083] |
| Extra fit on all blocks G | −0.000569 [−0.000992, −0.000169] |
| Extra fit on all remote blocks F | 0.000056 [−0.000068, 0.000181] |
| Static second shift on weak blocks T | 0.000122 [0.000032, 0.000225] |

The loss difference versus A includes the original four-coefficient feedback improvement. It provides no evidence for the additional conditional step. G is an exploratory comparator. There is no automatic substitution for the failed primary.

## Reproduction

From `experiments/icml2027`, use the environment and original private **training** cache prepared for [the frozen copy head](../copy_state/README.md). No development cache or model payload is required.

```sh
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider cue_feedback/tests
python -B -m cue_feedback.training --pilot "$PILOT" --private "$PRIVATE" > feedback.json
cmp feedback.json cue_feedback/evidence/training-2048.json
```

Every query was matched to a separate prefix-only oracle. The sequential and summed-logit scores agreed within 3.56×10⁻¹⁵ nats. The saved result reproduced byte for byte.
