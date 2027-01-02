# Where did the interrupted reader gain?

[Analysis plan](DESIGN.md) · [Closed experiment](../interrupted/TABLES.md)

This is an explanation of existing predictions. The repeated-span
labels use subsequent tokens. The code keeps them out of the reader
and checks the entire original report before constructing them.
This study cannot qualify a follow-up, rerank a model or reopen the
conditional one-page comparison.

## Result on 61,440 supplied targets

[Complete paired tables](TABLES.md) · [Aggregate](result.json)

The gain over calibrated recent memory was concentrated in repeated
text. Positions in runs of five or more tokens accounted for **23.29%**
of targets and contributed **+0.056652** nats per target to the overall
gain of **+0.055689**. Positions in shorter or absent runs contributed
**−0.000963** in total. Contributions divide by all 61,440 targets.
This explains how one group can account for more than the net gain.

| Longest shared run through the position | Positions | Share | Contribution |
|---|---:|---:|---:|
| Absent or one token | 21,555 | 35.08% | −0.007083 |
| 2 to 4 | 25,574 | 41.62% | +0.006120 |
| 5 to 16 | 11,250 | 18.31% | +0.029120 |
| 17 or more | 3,061 | 4.98% | +0.027532 |

The 3,061 positions in the last row alone contributed 49.44% of the
net gain. The posterior improved 88 of 120 reciprocal pairs. The
median gain was 0.012675 nats and the three largest gains contributed
0.020675 nats to the mean. After excluding all 14 pairs with any
32-token match, the remaining 106 averaged 0.032735 nats, or 0.032640
when domains received equal weight. Shorter matches are still possible.

These bins can include the beginning of a future repeated phrase.
Their contributions describe the fixed predictions. They cannot tell
us which context the model used to predict the first word. The earlier
distance criterion remains unmet.

## Reproduction

Use the [parent environment](../interrupted/README.md#reproduction)
from `experiments/icml2027`. Public tests require no language data.

```sh
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  interruption_repeats/tests interrupted/tests
```

The private replay uses exactly the ordinary inputs of the parent.

```sh
python -B -c 'from historical_reader import launch
import sys
launch(["-m", "interruption_repeats.run", *sys.argv[1:]])' \
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" \
  --private "$TERMS" --receipt "$RECEIPT" --shared "$SHARED" \
  --primary "$PRIMARY" --base "$BASE" > /path/to/first.json
```

Repeat with another output path. Compare both files byte for byte,
check `interruption_repeats.validate` and render the summary with
`interruption_repeats.report.render`. The report has no examples,
participant identifiers, prompt text or per-token predictions.
