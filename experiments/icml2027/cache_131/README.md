# How much do earlier exact continuations help beyond 65K?

[Design](DESIGN.md) · [Full baseline](evidence/step-10882.json) · [Native neural diagnostic](../source_131/README.md)

## After training at 131K

**The exact cache reduced loss on 35 of 36 pairs. Extending it past 65,536 helped only nine.** This [step 11,394 comparison](evidence/step-11394.json) holds the 65K neural prediction fixed. In the length comparison the buffer retains the last 65,792 positions. Extending the cache adds only positions at least 65,537 tokens away.

| Loss reduction, nats per target | Step 11,394, paired 95% interval | Change since 10,882, paired 95% interval |
|---|---:|---:|
| No cache to full posterior | +0.381961 [+0.264465, +0.520084] | −0.013334 [−0.019298, −0.008103] |
| Buffered to full posterior | +0.004503 [−0.002249, +0.012710] | −0.000479 [−0.001244, +0.000169] |
| Exchanged to intact full posterior | +0.006452 [−0.000424, +0.014823] | −0.000477 [−0.001242, +0.000170] |
| Buffered to full fixed | +0.002306 [−0.004514, +0.010721] | −0.000531 [−0.001306, +0.000135] |
| Full fixed to full posterior | +0.005051 [+0.000465, +0.010658] | +0.000226 [−0.000093, +0.000657] |
| Posterior length gain minus fixed length gain | +0.002197 [+0.000874, +0.003693] | +0.000051 [−0.000015, +0.000153] |

The 276 positions where a remote winner supplied the right ID contributed 0.011847 nats per target across the full denominator. The other 18,156 positions offset 0.007344. These labels describe the result after prediction. They are unavailable to a causal selector. The longer index increased loss on 25 pairs and tied on two. Both the length and exchange intervals cross zero. The registered criteria for lexical access and adaptation remain unmet.

At fixed full index and two queries, extending neural context to 131K increased loss by 0.003904 [0.000530, 0.007803]. The 131K neural contrast and the index contrast answer separate questions. The same 72 later training histories enter every comparison. Two independent replays agreed on the entire result, including the earlier record. The maximum independent NLL discrepancy across both checkpoints was below 5.4 × 10⁻¹⁵.

## Before training at 131K

At step 10,882 the longer exact cache had an uncertain advantage. With a fixed 65,536-token neural reader, adding the earliest 65,280 tokens to an index already covering the last 65,792 reduced mean loss by 0.00498 nats per target. Its interval includes zero. This is the baseline before 131K training. The registered primary endpoint is step 11,394.

## A large overall gain and a small marginal gain

The neural predictions stay unchanged across these comparisons. Positive numbers favor the intact full index. All rows concern the same 18,432 teacher-forced targets.

| Difference in NLL, nats per target | Mean | Paired 95% interval |
|---|---:|---:|
| Neural prediction minus full posterior cache | +0.39530 | [0.27481, 0.53639] |
| Buffered minus full posterior cache | +0.00498 | [−0.00208, 0.01367] |
| Exchanged minus intact full posterior cache | +0.00693 | [−0.00022, 0.01568] |
| Buffered minus full fixed cache | +0.00284 | [−0.00425, 0.01157] |
| Full fixed minus full posterior | +0.00482 | [0.00045, 0.01010] |
| Posterior length gain minus fixed length gain | +0.00215 | [0.00085, 0.00362] |

The measured gain from adding history favored the longer posterior cache on eight reciprocal pairs, the shorter cache on 26, with two ties at a 10⁻¹² threshold. A favorable mean can come from comparatively large gains on a minority of pairs. Only 609 successor distributions changed with length. At 276 target positions a winning remote posting supplied the right ID. These positions contributed +0.01259 nats on the full denominator. All remaining positions contributed −0.00761. This decomposition uses the observed answer, so it cannot select predictions at inference.

Holding the full posterior cache fixed and extending the neural input from 65K to 131K gave **−0.00448** [−0.00805, −0.00140] nats of gain. Its negative sign favors the shorter neural reader on this diagnostic. The model had finished only the 65K stage. An absolute improvement from adding a cache cannot by itself establish effective use of distant context. Neither registered rule passes on this baseline.

## What was checked

The earliest changed token group ends 65,537 positions before the first target. A 256-token buffer stays intact. We scored all 36 training-stream pairs, including both directions, with three English pairs and 33 math pairs. Earlier and later checks use the same public roster and neural archive verifiers. Every posting agreed with a direct prefix scan. At the baseline, individual NLL discrepancies in an independent implementation were below 4 × 10⁻¹⁵. Bootstrap intervals condition on one seed and these repeated records. The observations are excluded from model selection.

Use the [isolated historical reader](../historical_reader/README.md) to preserve the originally recorded code identity. From the experiment directory, with one CPU thread, a verified original source archive and no GPU visibility, use the following commands.

~~~sh
python -B -m unittest discover -s cache_131/tests
python -B -m unittest discover -s cache_131_stats/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","cache_131.run",*sys.argv[1:]])' --root "$ROUND_FOUR" --pilot "$PILOT" \
  --archive "$PRIVATE/source-131-10882" \
  --source b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a \
  --receipt 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff \
  | cmp - cache_131/evidence/step-10882.json
~~~

For the paired comparison append the authenticated 11,394 argument to each of the three lists in step order. Both neural checkpoints must precede these training packets. The code rebuilds the fixed posting index once per history and uses it for all supplied neural bases. Every probability is computed before the observed token enters the cache.
