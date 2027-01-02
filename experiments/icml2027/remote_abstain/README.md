# Return remote probability mass to the native reader

[Precommitted diagnostic](DESIGN.md) · [Parent value intervention](../remote_value/DESIGN.md)

The [allocation](shares.py) assigns a probability share to every winning occurrence under the original lookup and intact calibration. It keeps duplicate votes and the original distinct counts. Abstain returns only the remote shares to the native distribution. Rotate attaches those same shares to other words within the closed opening. Each forecast uses the same intact prior. Only the original parent updates it.

The [observer](observe.py) reads the verified parent lists through a private function copy with its original closure. No historical module or caller state is modified. The independent arithmetic compares backward allocation of occurrence mass to forward interpolation of word histograms. The [six paired comparisons](stats.py) include all 10,240 targets. Inferring immediate utility for Short requires both simultaneous lower limits strictly above zero. This diagnostic gives no end-to-end deployment decision.

## What changed when the reader could abstain?

[All six comparisons](TABLES.md) · [Aggregate](result.json) · [Earlier rotation](../remote_value/TABLES.md)

**The short gate failed its two-control test.** Intact votes beat scrambled words on all 20 reciprocal pairs, yet beat abstention on only eight. Both controls preserve the original occurrence weights and every local vote. Positive numbers favor keeping the distant votes.

| Short-match control | Difference in nats per target | Simultaneous 95% interval | Pairs favoring intact |
| --- | ---: | ---: | ---: |
| Scramble the distant words | +0.008155 | [+0.003902, +0.012408] | 20 of 20 |
| Return the distant mass to F2 | +0.001129 | [−0.002588, +0.004846] | 8 of 20 |

On all 10,240 targets, 2,155 predictions had distant short-match votes. In 338 of those predictions a distant vote supported the accepted token. The contribution from those cases was +0.007198 nats per target. The other 1,817 contributed −0.006069 nats per target. This breakdown uses outcomes to explain the small net effect. An online reader cannot use the partition to decide when to abstain.

The exact-match and combined effects remained uncertain. Removing the three most positive pairs reversed the average direction for **all three** abstention comparisons. Returning mass to the native model changes the current prediction while leaving the prior intact. A reader that learns from its own abstentions would follow a different trajectory.

These are exploratory results on the same packed histories that motivated the short gate. The distant votes came from an external index, with a 4K neural input. The result cannot justify a claim that a model understands a 524K document or that retaining this opening consistently improves language modeling.

Both authorized replays produced identical bytes and recovered the earlier rotation aggregate. From `experiments/icml2027` verify the public result with

```bash
python -BS -m remote_abstain.table remote_abstain/result.json \
  --sha256 74c1f6ad71401c699e52aa0b1a8eb93d0a57fc448d3737dd84c286f59ba1d840 \
  | cmp - remote_abstain/TABLES.md
```

## Generated checks

Use the original NumPy 1.26.4 environment in `experiments/icml2027`. These tests use generated IDs and artificial probabilities only. They do not require the public parent result.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s remote_abstain/tests -v
```

## Authorized offline replay

The parent `remote_value/result.json` must first be independently verified at SHA-256 `d7900eaf359cb9852b17acb4992ae0035baeda93d4a74827def2a72a30137704`. Use the unmodified parent source from `54a457c` and the same verified absolute paths as its [runner](../remote_value/README.md). Do not substitute other archives. The unchanged parent must reproduce byte for byte before any aggregate is emitted. The parent process already keeps 80 MiB of document buffers in addition to indexes, runtime and replay overhead. The generated test footprint excludes this cost.

```bash
nice -n 15 python -B -m remote_abstain.run \
  --pilot "$PILOT" --private "$PRIVATE" --first "$FIRST" --second "$SECOND" \
  --expected 6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0 \
  --receipt c63a07ffe0aa23d3329bb2d31abacacff4afd56c0876deb1e5c065f7d7afe8a0 \
  --source fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335 \
  --keyed 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b \
  > "$RESULT"
```

Only an aggregate goes to standard output. Use a fresh file outside the repository. No neural weights or checkpoint are loaded. Once an independent result digest is available, run the [public checks](table.py) with the standard library.

```bash
python -BS -m remote_abstain.table "$RESULT" --sha256 "$PIN"
```

The verifier reconciles source identities, parent counts, exact rotation, support transitions, remote mass, gate additivity, short-list sensitivity, intervals and decisions. Recomputing the bootstrap or individual probability checks requires the full authorized replay.
