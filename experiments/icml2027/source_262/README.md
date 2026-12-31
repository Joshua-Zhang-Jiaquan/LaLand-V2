# Two real sources with history beyond 262,144 tokens

[Plan](DESIGN.md) · [Eligibility](roster.json) · [Input audit](inputs.json) · [Exposure census](../source_figure/README.md)

The 524K training stage includes 1,536 ordinary packed rows, but the [training metadata](roster.py) yielded only two source members with enough consecutive text for this study. They have 268,511 and 323,835 tokens and come from different domains. Neither shares a parent or checked source identity with the earlier 65K or 131K studies. The [input verifier](inputs.py) reproduced the original row hashes and committed to eight distinct targets. These two selected records are training data. No sealed documents or standalone tests are involved.

## What the comparison can show

Each member contributes four windows with four disjoint 256-token targets. Measured backward from its end, their offsets are 0, 512, 1,280 and 2,048 tokens. The windows share most of their histories. Report two source means, with each source receiving half the weight. Do not count the windows or 2,048 targets as independent cases.

| View | Prefix before the target | Scored tokens | Total |
|---|---:|---:|---:|
| Short | 261,888 original | 256 | 262,144 |
| Full | 265,984 original | 256 | 266,240 |
| Exchanged | 3,840 from the partner then 262,144 original | 256 | 266,240 |

The nearest exchanged position lies 262,145 tokens before the first target. The short view and all its target positions are byte-identical to the corresponding suffixes of both alternatives. The extra 256-token buffer immediately before the short view protects the local writer from the exchange. Since the donor comes from another domain, a shift in vocabulary or topic could explain a response to swapping the opening.

Use the same checkpoint to predict each view. Native F1 is a separately trained single-reader control. Native F2 uses the residual second query. F2 first-only disables that correction in the same trained weights. Turn the direct pointer off separately in every case. The primary question at 11,650 is whether F2 with the pointer active beats both the short and exchanged views on **each** source. Require a separate gain in both contrasts on each source to attribute an advantage to the second query. An earlier matched comparison at 11,394 uses the same two records. [The interim reading is available](TABLES.md).

## Earlier reading after 131K training

At [step 11,394](evidence/step-11394.json), keeping the longer opening **increased** F2 loss on both sources. Full minus short was +0.002510 nats per target on A and +0.002139 on B. Replacing the first 3,840 tokens with the other source's opening slightly improved loss on both. The intact view therefore missed both directional predictions on each source.

Disabling the residual second query reduced full-view loss by 0.001228 on A and 0.000609 on B. Turning off the pointer changed the direction of the exchange contrast, but full history remained worse than short on both sources. The fine differences come from CPU BF16 scores and may be sensitive to precision. The [full table](TABLES.md) includes F1, all pointer controls and the two query contrasts.

These two training documents were scored before the model trained at 262K. **Step 11,650 is the registered primary measurement.** Neither reading can show population performance.

## Verification and work

The [checkpoint check](eligibility.py) requires separate commitments to the boundary receipt and training decisions, including any extra 131K probes. Each checkpoint must be earlier than step 11,651. A [single-process reader](observation.py) commits clean tokens, scores eight causal blocks and checks every historical address. On the first window of each source and every view, it compares a split prefill to direct prefill, changes a future token and compares the two ways of disabling the second query. The [private archive](capture.py) can resume only with the corresponding prefix receipt. The [paired review](paired.py) replays both archives and checks the signed effects using [independent FP32 sums](../source_262_stats/__init__.py).

Per checkpoint and arm, scoring the 24 views plus the direct checks requires 7,938,560 committed positions. Expected suffix decoder calls including integrity checks are 36 for F1 and 78 for F2. Each call projects four tiles of 64 vocabulary rows. These counts include ablations and verification and cannot be used as a deployment speed comparison.

From `experiments/icml2027` run the generated tests and check the local training commitments with the [historical reader environment](../historical_reader/README.md). The model commands require an eligible completed stage, authenticated training inputs and a private directory outside the checkout. Supply the boundary and decision hashes in F1 then F2 order when combining the two archives.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider source_262/tests source_262_stats/tests
python -BS -m source_262.roster --pilot "$PILOT" | cmp - source_262/roster.json
python -BS -m source_262.inputs --pilot "$PILOT" | cmp - source_262/inputs.json
python -B -c 'from historical_reader import launch; import sys; launch(["-m","source_262.capture",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --private "$ARCHIVE" --arm "$ARM" --step "$STEP" \
  --boundary "$BOUNDARY" --chain "$CHAIN"
python -B -c 'from historical_reader import launch; import sys; launch(["-m","source_262.paired",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --step "$STEP" --archives "$F1" "$F2" \
  --boundaries "$B1" "$B2" --decisions "$D1" "$D2" --receipts "$R1" "$R2"
~~~

For a partial archive, append `--receipt` with the last independently recorded cumulative digest to the capture command. To recheck a completed archive without inference, use both `--replay` and `--receipt` with its terminal digest.
