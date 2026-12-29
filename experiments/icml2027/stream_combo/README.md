# Do the row-level training optimizations work together?

[Design](DESIGN.md) · [Aggregate](evidence.json) · [Verifier](review.py) · [Reference updates](../route_replay/ddp.json)

**Yes on both generated CPU fixtures.** The six variants matched the previously recorded training trajectory, including after reloading the optimizer and after switching implementations at a step boundary. This result justifies a separate hardware comparison. It does not estimate a speedup, a memory peak, or model quality.

## Comparison

Cross two lexical paths with three vocabulary heads on each decoder. The [adapter](runtime.py) uses the original Python functions and privately binds the observation scopes inside the DDP forward and backward. Each rank uses a single CPU thread. Both implementations of the vocabulary reuse keep one detached BF16 copy of the active output table for the current row. The padded variant also writes each first-order gradient directly into a new full-sized FP32 buffer.

| Lexical work | Native vocabulary | [One cast per row](../stream_cast/README.md) | [One cast and direct padding](../projection_grad/README.md) |
|---|---|---|---|
| Recompute at each visit | native | cast | pad |
| [Prepare ranks once](../route_replay/README.md) | plan | plan_cast | plan_pad |

The [fixture](study.py) uses tiny models, one hierarchical masked decoder and one flat causal decoder. We compare each against its own reference. Each of two ranks processes four rows of 256 positions at every update. Both accumulate three local gradients and synchronize the fourth. Only rank zero receives linked targets. Per row the four 64-position segments are checkpointed in groups of two.

For each decoder, all six treatments take two consecutive updates from the same initialization. Then each reloads its own serialized state from update one into a fresh DDP model and AdamW optimizer and repeats update two. The five non-native treatments each repeat update two from the native state as well. We restore the CPU RNG after construction and reject any stale row resource. Each complete run therefore verified 24 updates on uninterrupted paths, 12 after reload and 10 after switching, for **46 global updates**.

The public receipt references the exact [distributed fingerprints](../route_replay/ddp.json) for all four reference updates. Each check covers rank-local input and accumulation hashes, summed loss statistics, gradient norm, synchronized gradients after clipping, parameters, optimizer groups and moments. The two ranks' gradient fingerprints differ through accumulation and agree on the synchronizing row. Timing and allocator counters do not enter numerical comparisons.

## Operator counts

The lexical plan was built eight times per update across both ranks, once per row. It occupied a cumulative 2,048 bytes over those separate lifetimes, with 32 forward segment visits and 48 replay visits. Each head with cast reuse made eight BF16 copies totaling 24,576 bytes over the same separate lifetimes.

| Decoder | Update | Original vocabulary calls | Recomputation calls | Direct derivatives in padded arm |
|---|---:|---:|---:|---:|
| Masked | 1 | 91 | 229 | 91 |
| Masked | 2 | 89 | 215 | 89 |
| Causal | 1 | 128 | 320 | 128 |
| Causal | 2 | 128 | 320 | 128 |

Each direct derivative corresponds to an original projection. Counting recomputation as additional gradient edges would overstate the work. The measured call counts are specific to these nested checkpoints and masks. They are separate from memory traffic per invocation.

## Reproduction

Use the CPU environment of the [original rehearsal](../route_replay/README.md). From `experiments/icml2027` the public check needs only the standard library. For fresh execution use an absolute path `OUT` to an empty private directory outside the repository.

```sh
set -eu
python -S -m stream_combo.review
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
PIN=2d59dceaa9dcb34d0188a507f2f6c4d765e54b365a8dba2bdb0eeae45637f5ce
test "$(python -m stream_combo.worker --identity)" = "$PIN"
for trial in first second
do
  python -m stream_combo.worker --expected "$PIN" --out "$OUT/$trial.json"
done
cmp "$OUT/first.json" "$OUT/second.json"
cmp "$OUT/first.json" stream_combo/evidence.json
python -m pytest --import-mode=importlib -q stream_combo/tests
```

The source fingerprint checks 119 loaded repository modules, the prior receipt, design and runtime. Two complete processes produced identical SHA-256 `61797f17a3034377c05e7e85b2b15b1f1dbd2a79edb39320b12d54f6ed1a4f82`. Between them we stopped a partial repeat during shared host memory pressure. That attempt produced no aggregate and contributes no rows. Eleven checks cover composition, cleanup, the public counts and negative controls.

This is a first-order CPU BF16 regression fixture. In-memory serialization does not simulate a worker dying during a distributed save. The direct-padding implementation is CPU-specific. Any hardware test needs the CUDA path, exact generated controls, measurements of synchronized complete updates and peak allocator usage, and a separately verified restart. No scheduler path or production model imports this package.
