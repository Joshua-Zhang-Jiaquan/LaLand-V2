# Independent CPU review

The [exclusion audit](exclusion-cpu.json) uses the memory and archive from architecture commit `52c103e`. The [retention probe](cache-b1d811e.json) uses controls commit `b1d811e`. Run these checks in the matching frozen source with this package on the import path. They use synthetic tensors exclusively and need no accelerator, corpus or checkpoint.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m numerics.exclusion --samples 16
python -m numerics.cache
python -m pytest -s -q experiments/icml2027/numerics/tests
```

## Positive-memory failure

The fixture uses six 16-token pages, a 64-dimensional head and one boundary at page four. Pages two and one become exact reads and page three is recent. Keys on the two promoted pages and the query equal +8 times the first basis vector. Other keys equal its negative. These are RMS-normalized, BF16-representable vectors. The forget logit is −10. Write logits are +8 on promoted pages and −12 elsewhere.

| Method | Raw background mass |
|---|---:|
| FP32 surviving subtraction | −0.00002353740 |
| FP64 explicit exclusion | +0.00001857277 |
| FP32 positive replay | +0.00001857276 |
| Evicted-only control | +0.00001857276 |

The subtraction lost one positive coordinate and flipped the mass sign for all 160 deliberately identical queries. The final mixed read remained finite and unchanged after rounding because the exact contribution dominated. This demonstrates cancellation before the read clamp. It does not establish that the pilot diverges.

The independent replay computes softmax features directly, applies every decay in order and omits only the exact writes. The FP64 reference also independently reconstructs the final read, including the 32 local slots and count adjustment. Each synthetic random case uses 66 pages and 160 queries at the last boundary. Keys and queries are RMS-normalized Gaussian vectors. Values are Gaussian. Each workload uses seeds 1–16. These are bounded stress cases, with no claim about the frequency on learned activations.

| Workload | Negative or zero coordinates | Negative or zero query masses | Worst relative mass error | Largest mixed-read error vs FP64 |
|---|---:|---:|---:|---:|
| Initial gates, random older pages | 0 / 2,048 | 0 / 2,560 | 5.94e−7 | 3.05e−7 |
| Near-minimum forget, recent pages | 0 / 2,048 | 0 / 2,560 | 7.51e−7 | 4.23e−7 |
| Same decay, high write contrast | 0 / 2,048 | 0 / 2,560 | 4.53e−4 | 4.20e−7 |

Eight of 491,520 rounded BF16 output elements differed from the same FP32 read using the independently reconstructed state. The worst relative state L2 error rose to 9.28e−4 under high contrast.

**Proposed guard.** Before division, count nonpositive coordinates and flag a residual mass coordinate at or below 16 FP32 epsilons times its pre-subtraction scale. This heuristic flagged the adversarial example and none of these randomized cases. It is not a proof of accuracy. For a flagged read, replay the background from a state preceding the earliest promoted page, preserving all intervening forget gates. A short resident suffix is sufficient only if it contains every selected page. Otherwise use an earlier state or a full positive replay, or stop promotion if replay is unavailable. Record the incidence and cost. Simply clamping a negative denominator cannot correct the numerator. This package leaves the training implementation unchanged.

## Prefix and teacher checks

A direct integer oracle agreed with the four-table lookup on 384 queries, including a single colliding bucket, uneven segments and simulated offsets ending at page 32,768. A shape-dependent risk remains before integer lookup. The same 128 random rows hashed together and separately agreed. After projecting each row onto a hash plane, 44 table codes differed on the recorded CPU build. This is a deliberately unstable tie case. Use a fixed summation order or a higher-precision fallback for near-zero dots before claiming unconditional split equivalence.

Changing a target plus its suffix left the current prediction unchanged on four tiny persistent diffusion-state configurations crossing decoder and hierarchy. Independently changing teacher targets changed the auxiliary loss while preserving logits, route selection and committed latent state. The teacher received no gradients. All five causal controls passed prefix perturbation checks. These cases do not replace full-length development qualification.

## Dense-control launch risk

The original dense controls retain all prior concatenated prefix K/V tensors before backward. The probe holds only weak references to outputs, deduplicates live backing storage and checks finite gradients. With 16 segments of 64 positions, one layer, and BF16, all 15 previous prefixes survived at checkpoint groups 1, 4 and 16. They held 7.5 times the final logical K/V size before backing-storage overhead.

For a single row of N positions, L layers, H KV heads and head width D, the final BF16 cache has `4 × N × L × H × D` bytes. Retaining every prefix multiplies this by `(segments − 1) / 2`. At 4,096-position segments, the original 200M implementation needs at least 110.25 GiB at 262,144 and 444.5 GiB at 524,288 just for retained prefixes. The 1B template reaches 1,143 GiB at 524,288. These are projections from program structure, with no large allocation. Hold those configurations pending rematerialization, parity checks and hardware qualification.

## Instrumented subtraction check

The [mass observer](../architecture/mass_audit.py) is active during the profiled second forward pass at each stage, excluding recomputation and the clean replay. It records the number of eligible FP32 denominator coordinates before the decoder clamp, the number nonfinite, the number nonpositive and those at or below 16 FP32 epsilons of the corresponding pre-subtraction mass. Empty backgrounds are excluded. Device reductions are detached. Each rank records counts with its measured execution and the public rollup sums the eight ranks.

This is a sparse sample in training time. No flags in a sample cannot establish stability at later updates. A flagged sample disqualifies promotion pending a positive replay or correction. Uncorrected and evicted-only controls contain no subtraction. Compare [the adversarial fixture](exclusion-cpu.json) with the same detector using the CPU tests in this directory.
