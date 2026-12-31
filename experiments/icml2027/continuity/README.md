# Same-source history in cycle-four training

In the first 120 updates at width 65,536, **7.73% of ordinary prediction targets had at least 16,384 earlier tokens from the same source member**. The [scheduled 524,288 stage](exposure.json) has just 68,058 ordinary targets with at least 262,144 such tokens, or 0.00845%. These occur in two members across two rows. None of that stage's 1,536 plain rows ends with 256 targets meeting this threshold.

A member is one contiguous slice of an original Nex record in the [row builder](../../hl-block200/build.py). Packing multiple members into one training row exposes the model to a longer prefix. The metadata establish continuity within a member. They cannot establish topic continuity, whether distant text is useful, what the reader retrieves or whether the model learned from it.

## Per-reader counts

The first row covers the supplied completed range of updates 8,835–8,954. Its end cursor is 4,757,120,000 physical positions. Execution status comes from the supplied range and is not independently verified here. The remaining rows describe the full schedule, including that prefix once in the 65,536 stage. They make no completion claim.

| Scope | Width | Physical positions | Plain rows | Single-member rows | Plain CE tokens | Synthetic rows | Synthetic CE tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| First 120 | 65,536 | 125,829,120 | 1,440 | 6 | 94,371,840 | 480 | 30,086 |
| Scheduled | 65,536 | 2,147,483,648 | 24,576 | 58 | 1,610,612,736 | 8,192 | 513,861 |
| Scheduled | 131,072 | 1,073,741,824 | 6,144 | 1 | 805,306,368 | 2,048 | 128,437 |
| Scheduled | 262,144 | 1,073,741,824 | 3,072 | 0 | 805,306,368 | 1,024 | 64,267 |
| Scheduled | 524,288 | 1,073,741,824 | 1,536 | 0 | 805,306,368 | 512 | 32,116 |

The [autoregressive decoder](../architecture/decoder.py) assigns cross-entropy (CE) to all plain positions and only annotated answers on synthetic rows. Each update contains 12 plain and four synthetic rows. The [training objective](../training/objective.py) normalizes these losses separately. CE counts describe supervision opportunities and do not measure their loss weights. The first 120 updates contain 94,401,926 CE targets in total.

## Fraction of plain CE targets by same-member history

The denominators are plain CE tokens above. Thresholds overlap. For a member of length `L`, exactly `max(0, L − d)` targets have at least `d` earlier tokens in that member. The initial token has zero history. A threshold equal to the whole row width is unreachable.

| Scope | Width | ≥4,096 | ≥16,384 | ≥65,536 | ≥131,072 | ≥262,144 |
|---|---:|---:|---:|---:|---:|---:|
| First 120 | 65,536 | 28.462% | 7.731% | 0 | 0 | 0 |
| Scheduled | 65,536 | 27.021% | 6.307% | 0 | 0 | 0 |
| Scheduled | 131,072 | 26.831% | 7.492% | 0.499% | 0 | 0 |
| Scheduled | 262,144 | 28.444% | 7.954% | 0.999% | 0.204% | 0 |
| Scheduled | 524,288 | 26.106% | 7.724% | 1.137% | 0.301% | 0.00845% |

In the first 120 updates, 45,767 of 368,640 targets in the last 256 positions per plain row individually had at least 16,384 prior same-member tokens. **176 of 1,440 rows** had this much history before the entire final 256-token span. Allowing the span to appear anywhere in a row increased support to 639 members across 534 rows.

The aggregate counts a complete continuation wherever a member has at least `d + 256` tokens. It also reports the maximum number of nonoverlapping 256-token target spans after that prefix, summed over members. For 262,144 prior tokens the final scheduled stage admits 264 such spans. Most share a source and overlapping history. Treating those spans as independent examples would overstate the evidence.

## Reproduce

From `experiments/icml2027`, set `TRAINING_ROOT` to the prepared bundle directory. Use Python 3.11 or newer.

```sh
python -BS -m unittest discover -s continuity/tests
python -BS -m continuity "$TRAINING_ROOT" | cmp - continuity/exposure.json
```

The verifier checks all 110 numbered training releases against [the trainer inventory](../training/config.py), using the [published screen digest](../evaluation/diagnose.py) for the initial 128 steps. It authenticates every numbered `rows.json` and decodes only the four long stages. It checks row lengths, packet boundaries, per-update task mixtures, answer intervals and the final 10B cursor. It opens no screen, development or token files. Row metadata alone cannot verify token payloads.
