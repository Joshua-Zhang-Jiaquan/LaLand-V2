# Nex-N3 H/L training in mixed FP8

[Training progress and paired results](../../../results/hl-nex-progress/README.md) · [Original pilot implementation](../README.md)

This trial tests whether native FP8 matrix multiplication helps the pilot at its existing batch size. The two trial arms run sequentially on one eight-H100 allocation. Before either timed run, the launcher restores the pinned state in each precision and executes one disposable optimizer update. The original launch failed during BF16 restore because the argument object omitted the model variant. The current version supplies the validated variant and seed.

## What changes

[precision.py](precision.py) selects the QKV projection, output projection and both feed-forward matrices of every Muir block in L, H and the refiner. These 152 matrices contain 332,660,736 weights. Calls with fewer than 256 input rows stay on the ordinary autocast path. The remaining calls use per-tensor dynamic scaling and native PyTorch scaled matrix multiplication.

| Operation | Precision |
|---|---|
| Forward dense products | FP8 E4M3 operands, BF16 output |
| Activation and weight gradient products | FP8 E5M2 upstream gradient, E4M3 weights or activations, BF16 output |
| Recurrent state, triangular solves and decay math | FP32 |
| Optimizer moments and master weights | FP32 |
| Embeddings, tied output head, gate, normalization and loss | Original pilot precision |

Rows are padded to a multiple of 16 inside the projection and trimmed before returning. Input gradients are trimmed too. Quantization runs independently on each rank. The harness preserves parameter identities, DDP reduction, optimizer state and recurrent history. FP8 hooks are removed before evaluation. It writes no training checkpoints.

## Paired test

[screen.py](screen.py) starts each arm from the same pinned step-1,250 H/L checkpoint, including AdamW moments, rank RNG states and the original cursor. Each arm runs **24 optimizer updates** through step 1,274, covering 12,582,912 positions and the original failure at step 1,262. Both arms use seed 42, 128 windows per update, context 4,096 and microbatch 16 per worker. The trial reserves 32 GiB for activation retention and uses a 54 GiB live-memory threshold for CE caching and minimum bucket width 128. The smaller retention budget provides space for casts.

Each worker tests native FP8 forward and backward products against FP32 on an unaligned input. An unsupported kernel, excessive relative error, nonfinite loss or gradients, missing FP8 calls, or a board estimate above 73 GiB fails the screen. Each arm has a fresh process group. The first four updates are warmup. [summarize.py](summarize.py) checks the checkpoint, configuration, counters, source counts and learning rates before reporting throughput, peak memory and final development CE. Scoring uses the same 32 development windows in BF16 for both arms. Timing excludes validation and includes data loading, quantization and synchronization. Memory peaks cover all training updates.

The 20 timed updates measure short-run performance. Longer runs and repeated seeds would be needed before changing the main training precision.

## Verification

Run the CPU tests from this directory with the reconstructed trainer and the parent pilot helper directory containing import1250.py on the Python path and the H/L test dependencies installed.

```bash
OMP_NUM_THREADS=1 python -m pytest -q
```

All 17 local tests passed, including the trainer restore and first update on a small CPU model. They cover FP8 casting, zero tensors, padded backward products, parameter ownership, checkpoint recomputation, multiple AdamW updates, a two-worker gradient check and rejection of invalid trial pairs. CPU tests dequantize FP8 operands for reference multiplication. They cannot measure native H100 performance.

Within an existing eight-H100 allocation, the [launcher](launch.sh) accepts a new output directory, the original private pilot root, the raw input directory and the offline wheel directory. The pilot root must contain the exact reconstructed source under `source/`, the original `import1250.py`, released store and matching a05 checkpoint artifacts.

```bash
bash launch.sh "$NEW_OUTPUT" "$PILOT_ROOT" "$RAW" "$WHEELS"
python summarize.py "$NEW_OUTPUT"
```

The public repository contains source and aggregate measurements. The training infrastructure retains weights, rank states and the corpus.
