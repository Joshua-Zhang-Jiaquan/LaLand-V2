# Frozen target placement for S23 and S24

A pre-run shape review found a placement error in the original training entry point. Constructing the student under a default accelerator device leaves a CPU-only, nonpersistent teacher projection in both latent diffusion recipes. The teacher activation lives on the accelerator. Their product would fail at the first supervised forward pass. No original screening attempt used this branch.

The [worker](worker.py) now selects [ops.latent_train](latent_train.py) for validated jobs with the frozen teacher. The [controller](controller.py) also checks that the requested release contains this entry point before admission. Existing release trees stay immutable. Record the new commit and release digest for both latent arms and require that exact origin for any continuation.

A scoped PyTorch buffer registration hook moves the single normalized FP32 projection to the device of the refiner's projection weights during construction. It checks the class, name, shape, gradient flag and local rank. It leaves ordinary buffers, parameters, the seeded CPU basis generation, teacher loading and forward equations unchanged. The same model, evaluator, recipe and optimizer sources remain byte-identical to those of S21 and S22. Checkpoints still omit this reproducible constant. The admission, release checksum and sidecar identify the placement code separately from the shared trainer checksum.

The CPU tests instantiate 200M and 1B local and persistent variants on the meta device. The original target buffer stays on the CPU in each case, and after placement every parameter and buffer shares the requested device. Synthetic CPU runs compare the entire state dictionary, frozen projection, RNG and every trainable gradient exactly and check teacher detachment. The tests also cover cleanup after errors. Execute the following with the usual research import path.

```sh
python -m pytest -q experiments/icml2027/ops/tests
```

The synthetic checks do not measure CUDA memory or throughput. Check finite updates, the real profile and checkpoint replay before extending either arm. Equal seeds and training positions do not imply equal initialization of every common tensor. In particular, modules initialized before the pointer can change its random draw. Interpret the single-seed comparison at the level of the complete systems.
