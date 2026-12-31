# Two address ranges with a single decoder

The [design](DESIGN.md) fixes the sample, policy and comparisons. The ordinary 131K decoder reads the global address pair and corrected memory. For the second pointer, [filter the native page ranking](../scope_pages/README.md) to the most recent 65K crop without recomputing the lexical search. Only the pointer pages change. Their content can still contain older information. The restricted pointer does **not** reproduce the neural state of a 65K model.

The statistical unit is a reciprocal pair of histories. There are 36 such pairs, three English and 33 math. Each history is scored in its original form and again after exchanging its distant prefix. The inputs are scheduled training records that first occur after both registered checkpoints. They cannot be used to select weights, rank training recipes or claim held-out performance.

## After training at 131K

**A second pointer helped relative to the global pointer, with no clear advantage over the restricted pointer.** The [primary endpoint](evidence/step-11394.json) scored 3.516817 nats per target. The global pointer alone scored 3.519810 and the restricted pointer scored 3.520798 in the same probability calculation. The paired gains of 0.002994 [0.000810, 0.005912] and 0.003982 [−0.000555, 0.011392] did not pass both tests.

The mixture gained 0.001288 [−0.004284, 0.008728] over the actual 65K crop. Replacing distant text increased its loss by 0.005615 [−0.000375, 0.013805]. Neither interval excludes zero. Mixing two full predictions still had lower loss by 0.002908 [0.001623, 0.004336] using the archived FP32 inputs. The global FP64 reconstruction differed from deployed FP32 by 0.000041 nats on average. See [all controls and changes across training](TABLES.md).

Only 75 of 1,152 blocks changed address pairs. The independent calculation agreed within 9 × 10⁻¹⁶ nats on the audit set. The archive replay matched the 36-pair capture, and two paired reports matched byte for byte. The step 11,394 capture receipt is `1ede645fa382c3eca6b3e3e596143ce023a73429e4b0c32e72ed8f7e5fd2c8c1`. Supply the [later native report](../source_131/evidence/step-11394.json) with its own receipt alongside the earlier native archive.

## Before training at 131K

At step 10,882, combining two pointers on a shared decoder reduced NLL by **0.003111 nats** relative to the global pointer on the same FP64 probability calculation. The paired 95% interval was [+0.000860, +0.006130]. Relative to the deployed FP32 path the reduction was 0.003069 [+0.000819, +0.006090]. This is an exploratory baseline on 72 scheduled training histories.

**The combined criterion remains unmet.** The interval against the restricted pointer spanned zero, as did the comparison with the shorter 65K reader and the exchanged-prefix penalty. The equal mixture of both complete archived predictions scored 0.003218 nats better than the single-decoder approach [0.002084, 0.004403]. This motivates keeping its higher workload visible.

The original inputs changed ordered page pairs on 60 of 576 blocks. Of these, 38 improved and 22 worsened. The 516 unchanged blocks contributed exactly zero. All 73,728 deployed and disabled reference log losses matched the earlier archive. The maximum discrepancy against an independent probability assembly was 1.78 × 10⁻¹⁵ nats over 256 checked targets. Two of the eight dense and mutation checks exercised different ordered pairs. The other six verified identical sources.

[Comparisons by position and language](TABLES.md) · [Aggregate record](evidence/step-10882.json) · [Table verifier](table.py)

Both checkpoints use the same protocol. Run `python -BS -m scope_mix.table` to reproduce the table. Replaying the baseline requires the cumulative receipt `6cecc10db3afecbf279498b60593d98d9017c8ad71cdf38084785c87e4ccc87e` and the original report and receipt below.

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
