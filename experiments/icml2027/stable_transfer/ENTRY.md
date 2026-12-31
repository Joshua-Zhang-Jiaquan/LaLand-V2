# Entry decision for late developmental transfer

**31 December 2026.** Proceed with the single [registered development comparison](DESIGN.md). The [training evidence](../stable_copy/README.md) passed all 512 numerical checks. The two required lower endpoints were positive, 0.000055 for static versus recurrent and 0.000360 for original versus recurrent. The independent audit passed three literal comparisons including the prefix edits. Both training reports reproduced byte for byte.

The [decision record](decision.json) binds the protocol, fit, training archive receipt, audit and implementation. The verifier checks these before reading the development panel. All vocabulary values after normalization must be finite, including classes other than the observed token. The stricter check is additional protection for the new implementation. Keep the original [failure](../copy_late/README.md) visible. Reuse only the original development panel and frozen weights. Do not access test or confirmation inputs or adjust any running trainer.

Use a new private output directory. Run in the repository CPU environment with one thread. Replaying an existing archive also requires the externally recorded final receipt.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m stable_transfer --root "$ROOT" --pilot "$PILOT" --private "$PRIVATE" --pin 89c6dce8ea1392057f4ab52c6b0d72e3bc2fe9ececb18d8c837ba7cff6643655
```
