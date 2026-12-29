# Frozen target placement for S23 and S24

A pre-run shape review found a placement error in the original training entry point. Constructing the student under a default accelerator device leaves a CPU-only, nonpersistent teacher projection in both latent diffusion recipes. The teacher activation lives on the accelerator. Their product would fail at the first supervised forward pass. No original screening attempt used this branch.

The [worker](worker.py) now selects [ops.latent_train](latent_train.py) for validated jobs with the frozen teacher. The [controller](controller.py) also checks that the requested release contains this entry point before admission. Existing release trees stay immutable. Record the new commit and release digest for both latent arms and require that exact origin for any continuation.

A scoped PyTorch buffer registration hook moves the single normalized FP32 projection to the device of the refiner's projection weights during construction. It checks the class, name, shape, gradient flag and local rank. It leaves ordinary buffers, parameters, the seeded CPU basis generation, teacher loading and forward equations unchanged. The same model, evaluator, recipe and optimizer sources remain byte-identical to those of S21 and S22. Checkpoints still omit this reproducible constant. The admission, release checksum and sidecar identify the placement code separately from the shared trainer checksum.

The CPU tests instantiate 200M and 1B local and persistent variants on the meta device. The original target buffer stays on the CPU in each case, and after placement every parameter and buffer shares the requested device. Synthetic CPU runs compare the entire state dictionary, frozen projection, RNG and every trainable gradient exactly and check teacher detachment. The tests also cover cleanup after errors. Execute the following with the usual research import path.

```sh
python -m pytest -q experiments/icml2027/ops/tests
```

The synthetic checks do not measure CUDA memory or throughput. Check finite updates, the real profile and checkpoint replay before extending either arm. Equal seeds and training positions do not imply equal initialization of every common tensor. In particular, modules initialized before the pointer can change its random draw. Interpret the single-seed comparison at the level of the complete systems.

## Full-width CPU check

Using the original screen recipes and the step-128 frozen teacher, [S23](../../../results/icml2027/screens/s23-projection.json) and [S24](../../../results/icml2027/screens/s24-projection.json) each completed a forward and backward pass with a BF16-autocast student and FP32 teacher. The probe fixes one artificial linked example and three random plain rows at width 96. It checks every trainable tensor and the detached teacher. Local and persistent refiner gradient norms were 0.3472 and 0.3460, respectively. Both pointer norms exceeded 0.08. This is a connectivity check at initialization, with zero optimizer updates. It gives no estimate of task accuracy or H100 performance.

Run each probe in a clean one-thread CPU process with the research import path. Outputs must be fresh. The release manifest, entry point, model source, recipe, teacher and probe are identified in each result.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m campaign.latent_preflight --private "$PRIVATE" --label 23-latent --out "$OUT/s23-projection.json"
python -m campaign.latent_preflight --private "$PRIVATE" --label 24-latent-persistent --out "$OUT/s24-projection.json"
```
