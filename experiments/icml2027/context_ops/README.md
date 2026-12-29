# Prefix interventions across the 16K screens

Each group runs the existing [context observer](../context_dev/README.md) once on every listed update-512 model. These are development diagnostics. No new training or nomination rule is implied.

| Group | Screen order | Scientific question |
|---|---|---|
| `decoder` | 25, 26, 27, 28, 29, 30 | Are prefix effects visible under AR, flat stacks and their loops? |
| `depth` | 31, 32, 33 | Do more updates or separate weights change prefix use? |
| `reader` | 08, 07, 09, 14, 15, 16 | Does the reader need exact lookup, the copy head or forgetting? |
| `memory` | 10, 11, 12, 13, 18, 19, 20 | Are the effects consistent across write, weighting and correction variants? |
| `controls` | 36, 34, 35, 37, 38 | How do the conventional architectures respond to distant evidence? |

Together with the [first five results](../../../results/icml2027/screens/CONTEXT.md) these groups cover 32 endpoints exactly once. The six earlier objective trials use a different comparison. The first model is the paired reference within each packet. A group contains multiple scientific contrasts. Only comparisons with a matched design can be interpreted as isolating one change. A difference across groups needs paired resampling from the original documents. The individual intervals alone cannot quantify that difference.

## Admission

All members must first finish and have independently reviewed screen exports. The registry recreates the original seed-42, 268,435,456-position recipes, checks the original scheduler exits, compares endpoint and report digests and verifies the full payload before submission. The worker repeats the identity checks, installs the pinned local tokenizer wheel and calls `context_dev` in its native mode with all eight ranks. The loader verifies the weights and training source against the deployed code. Each group reserves 45 minutes or six evaluation H100-hours at most.

Run this from the integration checkout as the operations owner. The default reconciles charges, freezes the published commit and checks admission without dispatch. Use `--submit` only after review. Each invocation uses the same exclusive resource lease as training and counts queued commitments.

```sh
python -m context_ops --private "$PRIVATE" --pilot "$PILOT" \
  --commit "$COMMIT" --group decoder
```

An existing job directory blocks resubmission. Reconcile a failed attempt separately and retain its cost. The result directory is `$PRIVATE/results/context-decoder` for the example. Preserve the completion SHA-256 independently. Use [private replay](../context_dev/README.md#private-replay) to verify all scores and publish only the reviewed aggregate. The protocol does not accept checkpoint overrides, confirmation or test panels, internal oracle reads or extrapolated depths.

## Separate scorer qualification

Use `--group suffix` for the [batched suffix profiler](../suffix_profile/README.md) only. The four step-512 payloads come from S17, S21, S27 and S28, in that order. Their independently verified digests and the scorer implementation digest are frozen in [registry.py](registry.py). This is a different measurement from the five prefix intervention groups. It compares scoring implementations on the same frozen weights. The result cannot substitute for any reported score.

The suffix profile reserves 90 minutes, at most 12 evaluation H100-hours. The worker installs the pinned wheel, checks its independent time margin, repeats source and artifact verification and launches the fixed NCCL command. All four payloads are hashed before admission and again by the loader. An out-of-memory condition or missing observation is a recorded failure. Keep the per-position records private. Verify the completion pin from the worker log and supply all four independent payload pins to the [replay command](../suffix_profile/README.md).
