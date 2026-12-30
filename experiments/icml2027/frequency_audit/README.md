# Does the choice of cross-entropy precision change the frequency result?

[Stopped original calculation and new protocol](DESIGN.md) · [Count control](../guarded_neural/README.md) · [Parent document scores](../../../results/icml2027/screens/SHARED.md#ordinary-text)

This is a separate development replay. It preserves the two guarded readers, negative control, checkpoint, inputs, masks, address mass checks and resampling. Both versions of each active score come from one forward pass. The deployed FP32 normalization remains in the native report. The wide report normalizes only the active logits in FP64. It uses the same native inactive scores. Neither report changes the precision of the network or learned pointer.

The verification checks each slot and reports the original threshold failures explicitly. It also tests the first pair against both observed discrepancies, computes confidence limits independently for each precision and requires agreement on both decision rules. A failed original comparison remains a failure, even when the new checks succeed. The worker uses private function bindings to reuse [the original caller](../guarded_neural/worker.py), without editing the published module.

## Reproduce

The 37 focused CPU tests include tiny models under FP32 and BF16, paired active loss and top-token parity, rejection of independently corrupted probabilities, and contradictory decisions on artificial inputs. These checks require no credentials or private material.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest --import-mode=importlib -q -p no:cacheprovider \
    experiments/icml2027/frequency_audit/tests experiments/icml2027/guarded_neural/tests
python -m frequency_audit.worker identity
```

Only the measurement owner should run the following with the approved S17 development material, frozen selector and the complete protected-text packet. Use a new private output directory. The digest binds the recorded software and runtime. After interruption, supply the independently retained last progress digest with `--resume`. For review supply the final digest from a successfully completed run.

```sh
SOURCE=e613fd148e4e16d554da14062421065c295e1da4fa86074c690ece1a98d027b1
python -m frequency_audit.worker run --data "$DATA" --parent "$PARENT" \
    --selector "$SELECTOR" --checkpoint "$CHECKPOINT" --expected "$SOURCE" --out "$OUT"
for name in first second; do
    python -m frequency_audit.worker review --data "$DATA" --parent "$PARENT" \
        --out "$OUT" --expected "$SOURCE" --complete "$COMPLETE_SHA" \
        --aggregate "$PRIVATE/$name.json" || exit 1
done
cmp "$PRIVATE/first.json" "$PRIVATE/second.json"
```

The analysis emits only aggregate scores and counters. Keep all per-document records private. The two reviews must match byte for byte. Neither is an additional training seed.
