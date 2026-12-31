# Late-step replication stopped at a numerical check

The [registered replication](DESIGN.md) loaded the frozen F2 at update 8,834. Its first 103 training documents passed and produced a verified private receipt. The 104th failed the original 0.0002-nat numerical condition. The [separate reproduction](../copy_numerics/README.md) found a maximum of 0.000208223 on this document, primarily from CPU FP32 vocabulary normalization. It also reproduced the first and last successful training documents.

There are **no fitted late weights or late development results** for this protocol. The earlier [step 2,048 result](../copy_state/TRANSFER.md) stands separately. No threshold was relaxed, document discarded or fix applied to any training worker. A different arithmetic implementation would need an independently identified run and its own validation.

## Reproduction

Use the same environment and private roots as the [earlier fit](../copy_state/README.md). Choose a fresh private directory outside the repository. Keep partial observations private. The fitting command is expected to stop with a nonzero exit in the reference CPU environment. Preserve the final receipt and the failure.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider copy_late/tests
python -B -m copy_late.fit --root "$ROOT" --pilot "$PILOT" --private "$PRIVATE"
```

The transfer adapter is conditional. Its tests verify that it cannot read development observations before passing the training and dense checks.
