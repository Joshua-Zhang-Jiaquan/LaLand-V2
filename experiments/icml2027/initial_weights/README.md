# Initialization controls at the full model dimensions

The [CPU reconstruction](cpu.json) used the 14 registered 200M recipes for S17 and S21–S33. Each starts with the same PyTorch seed 42. One model is instantiated at a time. The script fingerprints each named parameter's shape and contiguous FP32 bytes. Flattened encoder blocks map back to their original layer numbers for comparison. It counts shared weights once. It reads no data and loads no training checkpoints.

| Comparison | Initial parameter result |
|---|---|
| S17 / S25 / S27 / S29 | Identical after layer mapping |
| S21 / S26 / S28 / S30 / S31 / S32 | Identical after layer mapping |
| S17 versus S21 | 4 shared tensors differ |
| S21 versus S22, S23 or S33 | 12 shared tensors differ in each contrast |
| S22 versus S24, S23 versus S24 | 13 shared tensors differ in each contrast |

S21 and S31 share all 228 parameter tensors and 200,198,305 unique parameters. The repeated update introduces no new weights. In contrast, inserting a new module can change subsequent random draws even with identical top-level seeds. The full-scale pattern agrees with the [tiny numerical review](../mechanism_audit/README.md). This check reconstructs initialization on CPU. It cannot attest the raw random values generated on the original GPUs or the equivalence of all operations in a forward pass.

Two serial runs produced byte-identical output with SHA-256 `0ae71f6fc7b75d0aa57bd6574da607680c4bb1f7e300cade92a9c526c47a389f`. The report includes the local PyTorch version. Use a new destination.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m initial_weights.check --out "$NEW"
cmp "$NEW" experiments/icml2027/initial_weights/cpu.json
```

## Teacher and endpoint costs

The [teacher clock export](teacher.py) verifies the pinned objective teacher payload before reporting preparation at step 128. The [state clock export](clocks.py) verifies six student checkpoints against their public reports and reconciles post-update hours, save and exit events. These use private training receipts. Run before continuing the original screens.

```sh
python -m initial_weights.teacher --private "$PRIVATE" --out "$TEACHER_PRICE"
python -m initial_weights.clocks --private "$PRIVATE" --data "$DATA" \
  --public results/icml2027/screens --out "$STUDENT_PRICES"
cmp "$TEACHER_PRICE" results/icml2027/screens/teacher-clock.json
cmp "$STUDENT_PRICES" results/icml2027/screens/state-clocks.json
```

The scientific price includes the teacher's step-128 post-update clock and all forward passes in the student job. The final exit includes extra save work. Scheduler bills can also include startup and release delay. Never add the full teacher job to each student when accounting for actual allocation.
