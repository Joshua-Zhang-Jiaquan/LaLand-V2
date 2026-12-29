# Changing the copy reader on three frozen checkpoints

[Matched GPU observations](content-posthoc.json) · [Frozen reader and intervention](../../../experiments/icml2027/content_reader/README.md) · [Earlier routing experiment](CONDITIONAL.md)

## Decision

Keep the learned S17 reader as the native control. The synthetic replacement is strong on one binding layout and unreliable on revisions. The same source page still supports the answer when the query moves one token earlier, yet recovery falls to zero. These exploratory development comparisons do not qualify a new training recipe.

## What changed

At step 512, each 199.7M-class checkpoint supplies its own selection, hidden states, vocabulary and copy gate. The intervention replaces only the pointer distribution for informed slots. Only four of 32 positions have trained filters. Within an answer, different generated tokens may also change later hidden states. A third arm disables the copy head. Contexts, targets, seed schedules and prepared banks are paired. All three checkpoints processed 268,435,456 positions at 16K.

| Model | Complete evidence sets / 512 | Exact, native | Exact, frozen | Exact, head off | Native language NLL | Frozen language NLL |
|---|---:|---:|---:|---:|---:|---:|
| S08 pointer | 2 | 0 | 1 | 0 | 7.42894 | 7.43255 |
| S14 index | 5 | 0 | 2 | 0 | 7.29162 | 7.29821 |
| S17 lexical | 359 | 235 | 151 | 0 | 7.07439 | 7.07664 |

The linked panel has 16 queries per document across 32 documents. Each answer requires every token. The ordinary language panel has 64 documents per domain and a 256-token suffix, yielding 65,536 scored positions per length. Intervals use 10,000 paired document draws within groups.

## Where S17 changed

| Task | Trials | Native | Frozen |
|---|---:|---:|---:|
| Direct span | 128 | 122 | 122 |
| Updated value | 128 | 113 | 29 |
| Related records | 128 | 0 | 0 |
| Arithmetic | 128 | 0 | 0 |
| Single key | 40 | 4 | 36 |
| Evidence removed | 40 | 0 | 0 |
| Updated single key | 40 | 4 | 0 |
| Unrelated key | 40 | 1 | 38 |
| Shifted source | 40 | 0 | 36 |
| Query one token earlier | 40 | 4 | 0 |

The original single-key gain is 80.0 percentage points, with paired 95% interval [67.5, 92.5]. The frozen reader recovered 16/20 English and 20/20 Chinese cases. It reproduced three stale values after single-key updates, compared with zero for the learned reader.

All 84 fewer exact replies in the linked task totals came from updates. The linked difference was −16.41 percentage points [−19.73, −13.09]. Answer causal NLL rose by 0.2056 nats [0.1607, 0.2522]. Counting only the first query per document gave 9/32, down from 15/32. The unrelated-key probe uses a different layout and should be reported separately.

The 16K ordinary-language NLL difference was +0.00225 nats [−0.00459, +0.00920]. Its 4K counterpart was +0.00810 [+0.00168, +0.01448]. Positive differences are regressions. With the native copy head disabled, S17 scored 7.54866 at 16K and recovered zero linked answers. The panel does not justify applying this replacement universally.

## Verification

One eight-H100 worker used 0.516 scheduler H100-hours. The worker committed to the three private aggregates and the parent receipt before offline review. The [review command](../../../experiments/icml2027/analysis_dev/route_audit.py) checked the checkpoint digests, original anchor decision, frozen inputs, record completeness and recomputed all public aggregates. Use a retained private release for replay.

```bash
python -m analysis_dev.route_audit --name score-content --private "$PRIVATE" \
  --pilot "$DATA" --reports "$PRIVATE/screen/reports" \
  --decision "$PRIVATE/screen/anchor.json" --out "$NEW_REPORT"
```

The [companion-choice study](../../../experiments/icml2027/chain_transfer/README.md) uses a different reader and a different mixture rule. Its training-packet addresses cannot be substituted for generated GPU answers.
