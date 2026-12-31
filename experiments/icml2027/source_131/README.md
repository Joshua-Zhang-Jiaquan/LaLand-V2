# Continuous histories longer than 65K

The [predeclared design](DESIGN.md) uses the same 256 target tokens under an ordinary 65K crop, an ordinary 131K crop and a 131K history in which the first 65,280 tokens come from another member. The last 65,792 tokens are unchanged, including a 256-token buffer for the local mixer. Every replaced token is at least **65,537** positions from every scored target. Ordered sparse reads, linear memory and the second query have separate controls.

## After 131K training

**The linear state carries useful information from beyond 65,536 tokens, but the full prediction shows no reliable advantage over the recent 65K.** This is the registered step 11,394 measurement on the same 72 later training histories. They cover English and math only. Neither the longer input nor the second query satisfies a criterion for improvement here.

[Endpoint and slot results](TABLES.md) · [Step 11,394](evidence/step-11394.json) · [Paired changes](evidence/change-11394.json) · [First-block decision](../history_choice/README.md)

| Loss difference in nats per target | Step 11,394, paired 95% interval | Change since step 10,882, paired 95% interval |
|---|---:|---:|
| 65K minus 131K, native | −0.001665 [−0.007074, +0.004158] | +0.000684 [−0.000505, +0.001871] |
| Exchanged minus original, native | +0.002575 [−0.003084, +0.008913] | +0.000595 [−0.000959, +0.002138] |
| Exchanged minus original, same pages and copying disabled | +0.003688 [+0.001208, +0.006215] | −0.000142 [−0.001873, +0.001745] |
| One minus two queries at 131K, native | +0.000083 [−0.000188, +0.000368] | +0.000152 [−0.000231, +0.000557] |

The 131K NLL fell by 0.047666 across training and the 65K NLL fell by 0.046983. Both improved on these histories. Their difference in improvement remains uncertain. This comparison combines training time, new examples and the wider curriculum.

**Where the evidence changes.** The full reader selected a different ordered pair from the recent reader on 60 of 576 original blocks. With direct copying disabled, forcing the shorter reader's addresses at 131K reduced NLL by 0.001680 [0.000326, 0.003345]. With copying enabled that reduction was 0.001071 [−0.004778, +0.006298]. The controls point to a possible cost of broader routing. They do not identify its cause or establish that changing addresses alone improves the deployed predictor.

With the ordered pages fixed and both the pointer and linear paths disabled, the exchanged view again matched all 576 decoder inputs and all 18,432 token losses exactly. All three ordered address sequences matched across checkpoints. The later capture resumed after pair 31 from a verified prefix. The final 36-pair archive produced a byte-identical replay. Independent calculations reproduced the 90 contrasts per checkpoint and the matched changes. There is only one training seed. No input from this diagnostic is eligible for confirmation or architecture choice.

## Before 131K training

At the end of 65K training, F2's linear state carried a measurable signal from positions beyond 65,536. The original predictor still had no clear advantage over the shorter view. This is the baseline for [the registered comparison](DESIGN.md) with step 11,394.

[All contrasts and first-slot checks](TABLES.md) · [Complete baseline](evidence/step-10882.json) · [Independent numerical check](../source_131_verify/README.md)

| Intervention at step 10,882 | Difference in nats per target | Paired 95% interval |
|---|---:|---:|
| Native loss at 65K minus 131K | −0.002348 | [−0.007421, +0.003079] |
| Exchange loss minus original at 131K | +0.001980 | [−0.003288, +0.008098] |
| Exchange effect with the same sparse reads and pointer disabled | +0.003830 | [+0.002157, +0.005549] |
| Same intervention with linear memory disabled too | 0 | [0, 0] |
| One query minus two at 131K, fixed weights | −0.000069 | [−0.000306, +0.000161] |

The first two intervals cross zero. The controlled exchange result indicates sensitivity to the content of older writes after holding the ordered sparse reads fixed. With both linear paths and direct pointing disabled, the decoder inputs agreed on all 576 blocks and losses agreed on all 18,432 targets. This isolates a path through the model. It does not establish a net benefit from extending the input, semantic reasoning or a benefit from a second query.

The sample contains 33 math pairs and three English pairs. Its 72 uninterrupted prefixes come from later training packets. The 95% limits use 10,000 paired draws stratified by domain. The historical replay reproduced the aggregate byte for byte, and a separate checker regenerated 90 contrasts and their intervals from private losses. That checker verifies repetition counts and conservation across groups, but the private loss files lack per-block repetition labels. The original input audit covers those labels. Keep these observations outside recipe selection.

## How much evidence can these inputs support?

The [metadata replay](roster.json) identified 91 eligible members in 89 of 4,608 plain training rows scheduled after the 131K stage. It excluded 17 candidates already represented by the 65K panel and two from parents reserved for longer history. The remaining 36 reciprocal pairs contain **66 math and 6 English** inputs. Chinese and QA are absent. These examples cannot support a balanced four-domain conclusion. The assignment is fixed before scoring.

[Both input checks](inputs.json) verified all selected row hashes and unique crops and targets. In 576 scored prediction blocks, 564 complete continuations have no earlier 32-token match. The other 12 have their most recent match within the short crop. Four blocks have their most recent prior match for an eight-token cue plus the first eight targets in the exchanged region. For 537 blocks neither kind of match exists. These overlap counts describe opportunities for copying. They do not measure use of context, and shorter or implicit copying remains possible.

These are **future training packets** used as development diagnostics at two earlier checkpoints. The panel has 18,432 target positions, with 36 pairs as the units for uncertainty. No confirmation or test split was opened.

## Input verification

Run from `experiments/icml2027` with access to the registered training store. These two commands use standard-library Python, open no checkpoints and publish only aggregate counts and digests.

```sh
python -BS -m source_131.roster --pilot "$PILOT" | cmp - source_131/roster.json
python -BS -m source_131.inputs --pilot "$PILOT" | cmp - source_131/inputs.json
```

## Checkpoint procedure

The reader is F2 only. Its own verified stage gates determine eligibility. Use the pinned [window report](../window_gain/DESIGN.md) at exactly 10,882, then at 11,394. The runner independently reconstructs F2's profile, training cursor and development receipts, and replays its gate chain from step 128. This includes the 131K promotion probe at 10,882. A held F2, a missing intermediate probe or a later model cannot be substituted. A different reader's result has no bearing on these F2 measurements. If only F2 has reached an endpoint, the same validation accepts the F2 projection of the report with the step, cap, seed, ticket, split and unmodified F2 entry. No other reader is imputed. The CPU scoring procedure never grants stage promotion.

Use one CPU thread with BF16 autocast and a new restricted archive directory at each endpoint. The expected SHA-256 must be the independently recorded public profile digest. The training inventory and model store remain read-only. Never publish the raw archive or input identifiers.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python -B -m source_131.run --root "$ROUND_FOUR" --pilot "$PILOT" \
  --step "$STEP" --profile "$PROFILE" --expected "$PROFILE_PIN" \
  --private "$ARCHIVE" > "$AGGREGATE"
```

The command writes a cumulative SHA-256 receipt to standard error after each pair. Save the receipt outside the archive. To continue, append `--receipt "$LAST_PIN"` to the same command. To verify the full aggregate, add both `--receipt "$FINAL_PIN"` and `--replay`. A valid replay reproduces the aggregate byte for byte, with no model call. All 36 pairs must be present. The archive stores ordered page commitments, private per-position losses and control flags.

The later analysis recomputes both summaries, verifies the extension of the chain and compares the ordered address digests for the short, original and donated inputs. A mismatch rules out a fixed-address interpretation of the across-checkpoint change. The signed change is later minus earlier throughout. A negative change in raw NLL means improved prediction. Positive changes in gain measures mean increased benefit.

```sh
python -B -m source_131.trajectory --root "$ROUND_FOUR" --pilot "$PILOT" \
  --private "$EARLY_ARCHIVE" "$LATE_ARCHIVE" \
  --profile "$EARLY_PROFILE" "$LATE_PROFILE" \
  --report "$EARLY_REPORT" "$LATE_REPORT" \
  --expected "$EARLY_REPORT_PIN" "$LATE_REPORT_PIN"
```

## Reading the output

Both native effects must have strictly positive paired lower bounds for sample-level evidence of useful extra context. At 10,882 the 131K input exceeds the training length, so this is an extrapolation diagnostic. Step 11,394 is the primary endpoint. The per-domain means use three English pairs and 33 math pairs, with both directions retained together. The overall estimate weights each parent equally. The sample does not represent Chinese or QA.

The live and off entries retain and remove the direct pointer, respectively. Linear contribution uses the pointer-off donated-minus-original contrast at identical short-view page addresses, subtracting the corresponding contrast with both linear paths removed. Exact equality of all captured decoder input values and all zero-control losses is necessary for that interpretation. Region counts may overlap when a block reads two regions. Subgroups describe the sample and do not enter the primary decision. A gain on blocks without a full previous match still allows shorter copying, topic information and other indirect cues.

## Preparing the F2 report when other workers finish later

Use the [projection command](project.py) after independently verifying the
payload digest and full gate chain at that endpoint. It rebuilds the F2
entry with the same registered reader as the four-way window report and
replays all earlier F2 gates. A failure ends the command. No run can be
promoted by this path. The digest for the projected file differs from that
of a complete four-way report. Retain the projection across replays.

```sh
python -B -m source_131.project --root "$ROUND_FOUR" --step "$STEP" \
  --checkpoint "$F2_PAYLOAD_SHA256" --chain "$F2_GATE_CHAIN" > "$PROFILE"
sha256sum "$PROFILE"
```

When all four entries are available, require equality of
`source_131.project.subset(complete)` and the saved projection before
combining the records. This check covers F2 only. A four-model contrast
still requires complete matched inputs.
