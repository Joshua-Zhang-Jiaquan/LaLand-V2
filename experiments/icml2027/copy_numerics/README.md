# Why the late calibration stopped

The maximum discrepancy was **0.000208223 nats**, above the original 0.0002 cutoff. This occurred on one of the 256 targets of the 104th fitting document. The original stopping condition reproduced twice. The first and last successful documents also reproduced exactly, including all stored sufficient statistics. The [arithmetic replay](evidence/step-8834.json) matched byte for byte. This is training-only evidence. No late fit or development transfer resulted from this check.

## Where the difference arose

Run the [specified substitutions](DESIGN.md) in order. At the worst discrepancy, the installed CPU FP32 vocabulary normalization already accounts for almost all the final error. Repeated-address pooling and mixture arithmetic contributed comparatively little. The two normalization effects after pooling almost cancel. These are signed increments in the same target NLL.

| Substitution | Signed increment at the peak | Maximum absolute over 256 targets |
|---|---:|---:|
| Original FP32 vocabulary log-softmax | −0.000208352 | 0.000208352 |
| Mixture and assembly | +0.000000010 | 0.000000886 |
| Mathematically normalize assembled scores in FP64 | +0.000208082 | 0.000208082 |
| Use the installed final FP32 log-softmax | −0.000207963 | 0.000207963 |
| Total versus the FP64 reference | −0.000208223 | 0.000208223 |

Scoring the target directly with the original FP32 vocabulary normalizer still reached 0.000208342. Replacing only the last normalization with explicit FP32 log-sum-exp reduced maximum disagreement to 0.000087981 over this document. Using 1,024-class chunks there yielded 0.000088220. These substitutions are diagnostics on a failure selected by its discrepancy. They neither retroactively qualify the original run nor establish numerical behavior on accelerators.

## Reproduction

Use the original [late calibration directory](../copy_late/README.md) containing exactly the first 103 verified records. Run from `experiments/icml2027` with the repository root, this directory and `../hl-block200` on `PYTHONPATH`. Set `ROOT` and `PILOT` to the existing private cycle-four and pilot roots. The ceiling and the stopped document are pinned in the diagnostic.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider copy_numerics/tests
python -B -m copy_numerics --root "$ROOT" --pilot "$PILOT" --private "$PRIVATE" > diagnostic.json
cmp diagnostic.json copy_numerics/evidence/step-8834.json
```
