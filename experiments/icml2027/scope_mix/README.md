# Two address ranges with a single decoder

The [design](DESIGN.md) fixes the sample, policy and comparisons. The ordinary 131K decoder reads the global address pair and corrected memory. For the second pointer, [filter the native page ranking](../scope_pages/README.md) to the most recent 65K crop without recomputing the lexical search. Only the pointer pages change. Their content can still contain older information. The restricted pointer does **not** reproduce the neural state of a 65K model.

The statistical unit is a reciprocal pair of histories. There are 36 such pairs, three English and 33 math. Each history is scored in its original form and again after exchanging its distant prefix. The inputs are scheduled training records that first occur after both registered checkpoints. They cannot be used to select weights, rank training recipes or claim held-out performance.

## Work accounting

| Count over one checkpoint | Main predictions | Additional checks | Combined |
|---|---:|---:|---:|
| Decoder invocations | 144 | 16 | 160 |
| 64-row vocabulary projections | 576 | 88 | 664 |
| Vocabulary rows projected | 36,864 | 5,632 | 42,496 |

The counters in each capture receipt refer to the main predictions. A hook checks each decoder and vocabulary call there. A separate control reconstructs the native pointer from the original queries and gates on every history. Eight histories have additional independent replay, dense probability and future-token mutation checks. Each such audit costs a native pass with four tiles, one dense verification tile, a mutated pass with four tiles and two final distribution checks. The [report](report.py) accounts for these separately.

The extra gather in the policy runs across eight blocks whenever **any** ordered page pair differs. The number of changed blocks can understate the work. The reader also recomputes native pointer terms for the deployed FP32 check. There is no claim of free extra reads, measured speedup or bounded total inference memory from the projection counts.

## Reproduce

Prepare the [original 131K run](../source_131/README.md) and retain its private 36-pair archive and cumulative receipt. Run from `experiments/icml2027` using that snapshot's CPU environment and the verified [historical reader](../historical_reader/README.md). The wrapper restores the original model identity in an isolated CPU-only process. Use an empty protected directory for each new capture.

```bash
reader() {
  python -B -c 'from historical_reader import launch
import sys
launch(["-m", *sys.argv[1:]])' "$@"
}
inputs=(--root "$ROUND_FOUR" --pilot "$PILOT" --source "$NATIVE_ARCHIVE"
        --private "$PRIVATE_PAIRS" --expected "$NATIVE_REPORT_SHA256"
        --source-receipt "$NATIVE_RECEIPT")
reader scope_mix.capture --step 10882 "${inputs[@]}"
reader scope_mix.capture --step 10882 "${inputs[@]}" --receipt "$WITNESS" --replay
reader scope_mix.report "${inputs[@]}" --receipt "$WITNESS"
```

The receipt is emitted to standard error after each durable write. A partial capture accepts only its latest witnessed prefix with `--receipt`. Omit `--replay` to resume. Analysis requires a complete archive. Use the original report hash `b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a` and native receipt `0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff` at step 10,882. The step 11,394 comparison uses both archives with both values of each list argument, earliest first. Its paired change is calculated before resampling.

The [primary estimates](../scope_stats/__init__.py) use stable likelihood arithmetic. [Independent checks](../scope_stats/check.py) reconstruct 18 estimates per endpoint from the probabilities and draw counts. An unchanged ordered pair must return exactly the native score. The analysis separately checks every deployed and pointer-disabled loss against the original FP32 records, and the observation checks the ordered address digests from the independent crop.
