# Stable copy scoring at step 8,834

The [original scorer failed](../copy_late/README.md). This [separate training-only implementation](DESIGN.md) passed its tighter checks. On the second training packet, adding the scalar recurrence to a static calibration reduced 16K loss by **0.000242 nats per target**. The [earlier fit](../copy_state/README.md) at step 2,048 gave 0.004588 on the same comparison. The late effect is much smaller. Changes in model, fitted coefficients and training progress coincide.

[Training aggregate](evidence/training-8834.json) · [Literal verification](evidence/training-8834.audit.json) · [Independent transfer protocol](../stable_transfer/DESIGN.md)

## Numerical checks

The 256 fitting rows contribute one 16K calculation each. The 128 comparison rows contribute both 16K and 4K calculations on each final 256-token suffix. This yields 512 observations, 131,072 scored slot evaluations and 98,304 distinct row and slot positions. The arithmetic test preserves the trained BF16 model outputs. The new path splits centered FP32 vocabulary mass into groups of 1,024, sums the groups and takes a single log.

| Error comparison | Maximum absolute difference, nats |
|---|---:|
| Target formula against FP64 | 0.0000018121 |
| Full distribution against FP64 | 0.0000033625 |
| Target versus full distribution | 0.0000019073 |
| Original CPU scorer against FP64 | 0.0002657376 |

Every new comparison stayed within 0.00002. The old implementation exceeded 0.0002 on **16 slot evaluations across 12 observations**. One was the original stop. The remaining 15 exceedances occurred in the subsequent 408 observations. All 103 earlier FP64 records matched byte for byte. The new qualification measures observed-target errors. Full-vocabulary verification below covers three diagnostic inputs. Both approaches reuse the same deterministic trained head. They may recompute gate and pointer terms during checking. These measurements provide no accelerator or latency result.

The [independent audit](audit.py) enumerated all classes for the first fitting input and the first comparison input at both lengths. Across the eight methods and two contrasts the maximum discrepancy from the literal reference was 1.78 × 10⁻¹⁵ nats. The maximum normalization error was below 2.86 × 10⁻¹³. The two-level full score agreed within 0.00000078 nats there. Edits from slots 0 and 11 onward passed prefix checks on all three inputs. Both JSON reports rebuilt byte for byte.

## Fitted recurrence

Positive differences favor D. The model and fit use seed 42. Intervals resample the 128 training comparison rows in pairs across treatments, with 10,000 draws. This is calibration evidence on training data. The second packet does not provide an independent generalization result.

| Comparison | Mean nats per target [95% interval] |
|---|---:|
| Static C minus D at 16K | +0.000242 [+0.000055, +0.000445] |
| Native A minus D at 16K | +0.000889 [+0.000360, +0.001467] |
| State clamped minus D at 16K | +0.000347 [+0.000130, +0.000585] |
| Last residual only minus D at 16K | +0.000206 [+0.000050, +0.000378] |
| Static C minus D at 4K | +0.000261 [+0.000066, +0.000474] |
| Additional C minus D gain at 16K over 4K | −0.000020 [−0.000100, +0.000058] |

The increase with length is unresolved. Both primary lower bounds at 16K are positive. The [entry decision](../stable_transfer/ENTRY.md) uses these stricter criteria and all three independent audits. The older fitter's internal flag alone cannot admit a new study.

## Replay

Work from `experiments/icml2027` using the repository environment with one CPU thread and no visible CUDA devices. Preserve the original stopped archive. The first command below replays all 512 private observations. To collect a new independent archive use a fresh private directory and omit the receipt and replay arguments.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fit=stable_copy/evidence/training-8834.json
receipt=$(python -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$fit")
python -B -m stable_copy --root "$ROOT" --pilot "$PILOT" --failed-private "$STOPPED" --private "$PRIVATE" --receipt "$receipt" --replay | cmp - "$fit"
python -B -m stable_copy.audit --root "$ROOT" --pilot "$PILOT" --failed-private "$STOPPED" --private "$PRIVATE" --report "$fit" --expected 65880e3df70741296d1b8512cfa1472d17c6a1356d37fd323ddfdc3b9a922352 | cmp - stable_copy/evidence/training-8834.audit.json
```
