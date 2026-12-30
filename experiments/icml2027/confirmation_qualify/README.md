# Eight-H100 synthetic confirmation smoke

This one-shot check exercises the opt-in `confirmation_training` runtime under NCCL. It uses generated inputs and a small synthetic teacher. A passing receipt authorizes no training. Each production arm still needs the registered 120-update qualification at each width and every applicable development gate.

## Scope

* The model is a 57,665-parameter masked-block student with 56,641 trainable parameters, a 96-token synthetic vocabulary, lexical retrieval, a 64-wide copy head and two rounds of persistent latent diffusion. A synthetic, frozen 44,704-parameter teacher supplies detached targets. No model or token payload enters from an external file.
* Each of eight H100s receives four generated 16,384-position rows, three plain and one linked. The native update computes BF16 projections, the global objective, DDP reduction, gradient clipping and fused AdamW. Rank-local hooks capture unreduced derivatives on update 1. Each rank independently averages the eight inputs in FP64 and applies the clipping rule. The receipt checks that the distinct local inputs lead to the same synchronized loss, derivative, parameter and optimizer digests.
* Only rank 0 writes the new first-step snapshot in the scratch directory. The worker recreates the student, teacher, optimizer and DDP wrapper before loading the verified bytes on every rank. It replays update 2 and compares all clipped gradients, parameters, both moments, AdamW counters and loss components. The scratch checkpoint is removed after every rank restores successfully.
* Three seed labels, eight ranks and six row shapes exercise the real balanced order, corruption, masked and AR target agreement, absolute latent offsets and split invariance. Shapes include the 15,936 alignment row and the widths 16,384 through 524,288. The longer checks generate only addresses, synthetic inputs, masks and small noise slices. No long model forward or standalone context benchmark runs.
* The CPU oracle uses full Python integer products and a published Philox4x32-10 zero-vector check. It independently derives each permutation, rank placement, stochastic key and final counter. Each rank compares 128 words per case, totaling 18,432 raw words, and checks the corresponding inverse-normal conversion against the scalar CPU reference. Native corruption masks are regenerated on their original device.
* Calls follow steps 1, 2, two independent restores of 2, then 3, 4, 5 and 6. Only the final four updates contribute to reported synthetic throughput. A separate operator trace on the initial update 2 counts logical matrix work including the teacher. Version 2 meters each retained update and requires the first restored pass to reproduce the sampled count on each rank. A second restore repeats that update without instrumentation. Check the losses, all gradients, parameters and moments against the metered pass using the frozen replay tolerances. The smoke binds the [observer source](../confirmation_ops/matrix_meter.py). Historical v1 receipts belong to their original releases. Timings and occupancy for this tiny shape cannot establish the production model's throughput or memory requirements.

## Resources and release

Use one dedicated node with eight H100s and an independently enforced 30-minute reservation, at most four H100-hours. The runtime checks an internal 1,500-second budget at synchronized boundaries, uses a 180-second process-group timeout and caps the PyTorch allocator at 35% per device. Reported worker GPU hours exclude scheduler provisioning, process startup and final receipt handling.

Dependencies are the frozen `confirmation_training` runtime from commit `5f294af`, its pinned Python dependencies, PyTorch with CUDA and NCCL, NumPy and the Python standard library. The runtime digest is `e8eecec02fe951e0bd278d72d2b1f88bd12eb9580e2dd58b051e0d07287a622d`. The normal release process includes the seven top-level Python source files in this package. It excludes tests. No C++ oracle, wheels, tokenizers, scheduler credentials, training manifests or external checkpoint paths are needed.

The operations owner checks the complete deployment manifest and supplies its SHA-256 independently. Run from the approved archive. `OUT` must be a fresh absolute path outside the archive, with its parent directory already present. Write logs in a separate directory.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
torchrun --standalone --nproc-per-node=8 --module confirmation_qualify run \
  --out "$OUT" --release-sha256 "$RELEASE_SHA"
python -m confirmation_qualify verify \
  --out "$OUT" --expected "$COMPLETE_SHA" --release-sha256 "$RELEASE_SHA"
```

The completion pin is the SHA-256 of the exact `complete.json` bytes. That file commits the canonical `evidence.json` and independently reconstructed aggregate summary. Those two files are the complete successful inventory. The Python API is `confirmation_qualify.verify.replay(out, expected=complete_sha, release_sha256=release_sha)`. Offline replay accepts the same frozen Python source in a checkout without the deployment manifest. It still requires both externally supplied pins.

A structurally invalid record raises an error. A verified record can have `passed=false` with named failure conditions. Inspect both `verified` and `passed`, plus the release, device and world. No command here can grant a production permit. Keep raw evidence private to the reviewing team. The output summary contains aggregate measurements only.

## CPU verification

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m pytest --import-mode=importlib -q experiments/icml2027/confirmation_qualify/tests
```

The CPU suite uses a real BF16 forward/backward at 256 tokens, an invented reduction, an AdamW restart, synthetic placement at every scheduled width and fabricated telemetry for receipt fault injection. It measures no H100 performance and provides no evidence of model quality.

### Numerical check for version 2

On the single-thread CPU BF16 teacher and student fixture, an exact comparison between a measured and an uninstrumented update initially failed. The largest absolute difference was 4.55 × 10⁻¹³ in the combined parameter and optimizer vector and 1.14 × 10⁻¹³ in the gradient. Separate observations of forward, backward, clipping and the optimizer isolated the difference to backward. The full ATen tracer and light observer agreed exactly on this fixture.

The [regression](../confirmation_ops/tests/test_totals.py) requires exact agreement between observers and checks the uninstrumented CPU result with zero relative tolerance and 10⁻¹⁰ absolute tolerance. Hardware qualification also requires a restore without either observer and the original independent numerical limits. The synthetic result cannot establish bitwise equality for an H100 run or negligible training overhead.
