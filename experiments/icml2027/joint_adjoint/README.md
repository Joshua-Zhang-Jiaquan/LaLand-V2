# Joint K/V and gate-history adjoints

**Decision.** A small, separately reviewed H100 **operator** comparison is scientifically useful. The open issue is the reduction order for repeated BF16 and FP64 page gradients on CUDA. Keep the existing training workers, recipes and eligibility rules unchanged. This CPU prototype cannot qualify training, establish a speedup or show linear end-to-end scaling. It introduces no optimization switch in any existing release.

## What applies to the current experiments

The [campaign matrix](../campaign/matrix.py) defines S17 and all its S21–S33 anchored variants with **additive** memory and surviving correction. Their lexical retrieval has no learned score gradient. They have no FP64 gate-history archive. For these models the joint variant reduces to the K/V trial. S09 uses forget, S10 uses write, and S11 and S13 use both gates. Those variants have an additional differentiable gate archive. Their exhaustive router is a separate scaling issue.

The [published 16K screen profiles](../../../results/icml2027/screens/README.md#eight-h100-profiles) reported zero subtraction flags for S17, S21–S25 and S31 at the time of this audit. The existing release remains usable for those observed exploratory comparisons subject to its original qualification rules. The [mass observer](../numerics/README.md#instrumented-subtraction-check) samples a forward at the opening of a stage. It does not cover other updates or bound small positive relative errors. No training trajectory, private data, checkpoint or evaluation was opened here. The synthetic findings give no observed incidence, change in loss or reason to rerank the screens.

## Separate pre-existing numerical issue

[correction.json](correction.json) records native surviving correction against [positive FP64 replay](../numerics/exclusion.py). The same promoted pages and their following decays apply on both paths. Native K/V, grouped K/V, and grouped K/V plus history matched **byte for byte** on every reported stress case, including the failures. The precision loss originates in the FP32 subtraction. Grouping adjoints preserves it.

For a multi-cut read, the reference removes the promoted writes and keeps their forget operations. The probes use 64-wide heads, BF16-quantized inputs, FP32 derivatives, a fresh fixed linear probe, and a separate test of the combined attention output. Query mass is measured **before** the decoder clamp. Gate derivatives are with respect to the positive factors. The mixed calculation includes all 48 exact and 32 local slots, a fixed count calibration and the decoder clamp on the native path. The oracle directly normalizes both partitions in FP64.

| Memory and fixture | Max relative query mass error | Flagged of 128 | Worst state-gradient relative L2 | Mixed read max absolute error | Mixed-gradient relative L2 |
|---|---:|---:|---:|---:|---:|
| Additive, initial | 6.36e-7 | 0 | 2.15e-7 | 2.10e-7 | 3.47e-7 |
| Additive, opposed keys | 6.27e-4 | 0 | 3.18e-7 | 1.19e-7 | 3.37e-7 |
| Forget, opposed keys | 8.83e-5 | 0 | 5.45e-7 | 1.06e-7 | 3.25e-7 |
| Write, opposed keys | 1.66e-2 | 64 | 3.58e-7 | 7.24e-8 | 2.60e-7 |
| Both gates, initial | 4.11e-7 | 0 | 2.29e-7 | 1.65e-7 | 3.24e-7 |
| Both gates, strong decay | 4.97e-7 | 0 | 2.61e-7 | 3.72e-7 | 2.85e-7 |
| Both gates, high write contrast | 3.23e-4 | 0 | 1.56e-3 | 4.00e-7 | 2.94e-7 |
| Both gates, opposed keys | 2.34 | 64 | 2.28e-3 | 7.23e-8 | 3.71e-7 |

The last case yields **−2.489e−5** query mass where FP64 gives **+1.857e−5**. Additive memory under the same key geometry gives **+0.341528** against **+0.341742**. Its raw mass error exceeds 1e−4 despite zero flags. This extra additive stress comparison is outside the frozen H100 qualifier, which tests additive on the initial random fixture. High write contrast also illustrates that a clean coordinate sample can coexist with inaccurate gradients.

The state-gradient column takes the worst per-input relative L2 for the raw linear state probe. The mixed-gradient column compares the concatenated derivatives of the combined read with respect to K, V, all enabled gate factors and Q, keeping local K/V fixed. The exact softmax arm dominates the opposed-key example. The final read and its mixed gradient can remain close while one underlying mass has the wrong sign. These examples neither certify training stability nor demonstrate a training failure. Preserve the negative cases for a separate precision investigation.

## Intervention

[trial.py](trial.py) reuses [GroupedPages](../long_audit/sparse_trial.py) without modifying it. The two axes of each FP64 history payload, `[2*d_h,1]`, become a storage-sharing view `[16,d_h/8]`. A read restores the original shape before coefficient exponentiation. The factor axis can itself have length 16 on the tiny model. Dispatch distinguishes FP64 factors from FP32 and BF16 K/V. The training recurrence, exact-page exclusion, selection, raw copy IDs, route labels and clean writes remain native.

The disposable process replaces two module-local archive lookups for the duration of one forward and backward sequence. It restores them even on exceptions. Run single-threaded and from an empty training prefix. Imported device-local factor prefixes are tested separately. First derivatives only. No inference, host offload, eviction, mutation of shared storage, dynamic worker activation or higher derivatives. The experiment does not serialize autograd nodes.

### Three sets of evidence

* [archive.json](archive.json) compares all output and input-gradient bytes for FP32 and BF16 K/V with FP64 gates. Twelve paired fixtures check 8,925,184 elements per candidate. These cover repeated indices, shared leaves on successive cuts, low and high invalid IDs, an all-zero upstream, uneven final cuts and random references. Duplicate slots intentionally stress the operator even though the model selects unique pages. The comparator detects signed-zero changes and rejects nonfinite values.
* [replay.json](replay.json) exercises reduced models with one encoder and one decoder layer. Each update processes the rank-0 contribution of a synthetic 16-row layout, one plain and one linked row, with the native global loss coefficients and a local unfused AdamW step. No distributed reduction occurs. The row seeds, masks, teacher inputs and examples are artificial. A native first step supplies nonempty moments. Compare the uninterrupted second step to independent restores for native, K/V-only, joint, traced native and traced joint. Check all parameter gradients before and after clipping, both moments, step counters, parameters, RNG state, stateless latent noise, routes including recomputation, losses and sampled mass. Each original forward prepares exactly one selection per block. The indexed gradient norm exceeds 4.9 and exercises clipping.
* The additive lexical arm matches S17's memory and retrieval choices at toy size. Two gated stress combinations cover lexical retrieval with deterministic persistent refinement and masked decoding, plus indexed retrieval with supervised scores, a detached synthetic teacher, persistent latent diffusion and AR. These stress combinations occupy no screen slots. The largest nested case has 17 cuts with outer group 16. The fixed replay tests use [ScheduledModel](../long_training/policy.py) at toy widths and include a short last cut. These checks do not run the 65K worker, authenticate a release, test a real teacher or time the full stage.

### Observer effects

All eight cases matched every checked byte across clean native, restored native, K/V-only and joint. Independently traced native and joint also matched byte for byte. This includes the reduced [fixed-segment](../long_training/policy.py) path, with 64-position cuts and a final 32-position tail. The nested 17-cut case used outer group 16 and recorded 98 route and latent-noise calls including recomputation. Each physical execution used the same chosen pages in the same order for the compared pair.

**Comparing traced to clean execution is a different check.** Five of eight cases had small rounding differences in gradients and post-step state. The maximum raw gradient change was 3.64e−12. The largest difference across model and AdamW state was 1.12e−8. These differences arose with both adjoints identically. The largest fraction of the per-value tolerance `1e−5 + 0.002 × abs(clean)` was 0.000425. Both additive lexical cases and the 17-cut indexed case were byte-exact under tracing. All cases preserved the compared losses, masks, selections, sampled mass summary, noise and RNG across tracing. [replay.json](replay.json) preserves nonzero differences even where the [qualification tolerance](../training/qualification.py) would accept them. The instrumentation uses the worker's CPU dispatch sections with additional route and noise observations in this fixture. Keep an independent clean execution for commit.

## Cost and residual blockers

Let a segment have L positions, the row C equal segments, H K/V heads and width D. Each native differentiable gather backward creates the gradient for every prefix chunk it visited. The page index mask comes after indexing, so even empty reads cause this allocation. Define `P = L × C × (C + 1) / 2`. Summed zero-buffer payload is `4 × H × D × P` bytes for BF16 K and V, plus `H × D × P` bytes for FP64 gate history when used. These are logical cumulative writes per streamed row. A single corrected read bank is shared across layers. There is no per-layer multiplier for this research model.

| Positions | Cuts of 4,096 positions | Native K/V zeros MiB | Additional gated zeros MiB | Final K/V plus gated history MiB |
|---:|---:|---:|---:|---:|
| 16,384 | 4 | 20 | 5 | 10 |
| 65,536 | 16 | 272 | 68 | 40 |
| 131,072 | 32 | 1,056 | 264 | 80 |
| 262,144 | 64 | 4,160 | 1,040 | 160 |
| 524,288 | 128 | 16,512 | 4,128 | 320 |

The table uses H=2 and D=64. H=4 doubles those byte counts. The 16K row is a hypothetical streamed schedule. The actual packed screen has a different schedule. At 524K a 128-wide FP32 learned score gather adds 1,032 MiB per differentiable scoring path. This remains dense. Detached labels and fixed lexical selection do not create that score backward.

[Operator traces](operator.py) use the existing PyTorch storage observer with weak references. They count newly observed eager tensor storage during backward, including COO values and indices. Inputs, saved tensors and output seeds are excluded. Dispatcher-visible cumulative bytes differ from peak resident storage, allocator accounting, memory traffic and elapsed time. No hardware throughput estimate follows. The 65K trace uses a reduced head width. The remaining traces hold positions fixed and increase the number of cuts at production head width.

| Positions | D | Cuts | Native MiB | K/V only MiB | Joint MiB | Native / joint visible peak MiB | Prior tensor references native / joint |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 8 | 16 | 144.38 | 56.76 | 35.24 | 15.38 / 5.69 | 96 / 324 |
| 4,096 | 64 | 16 | 72.19 | 27.57 | 16.51 | 7.69 / 2.78 | 96 / 324 |
| 4,096 | 64 | 32 | 135.47 | 41.78 | 18.63 | 8.84 / 2.84 | 240 / 1,104 |
| 4,096 | 64 | 64 | 258.86 | 68.10 | 20.92 | 10.05 / 2.82 | 576 / 3,888 |
| 4,096 | 64 | 128 | 502.31 | 117.90 | 22.36 | 11.27 / 2.79 | 1,344 / 14,208 |

The prototype keeps the native binary prefix tree. Its concatenations copy O(N log C) payload in equal cuts. Chunk visitation, unique keys, COO coalescing, dynamic masking, gather/scatter and checkpoint recomputation remain. For C a power of two, accumulated pre-cut tensor references over three archives grow from `3C log₂(C)/2` to `3C(C−1+3 log₂(C))/4`. Every active chunk of lifetime s contributes s+1 down to 2 aliases before merge. Aliases share payload but consume Python objects and checkpoint metadata. This leaves a quadratic reference count. The unmodified execution tracer can count a sparse output by dense logical `numel()`. Its unmodeled-output estimate is unsuitable for storage accounting. Full-length H100 memory, runtime, rank communication and post-restoration determinism remain open.

## Hardware decision and smallest useful gate

The [frozen 65K operator qualifier](../long_probe/README.md) is an eight-H100 diagnostic with independent workers, BF16, compute capability 9.0, no MIG, at least 32 GiB total and 8 GiB free per GPU, an allocator cap of 25%, and TF32 disabled. It checks dense append, clean-prefix causality, correction and standalone K/V gradients. The K/V trial includes a differentiable prior, repeated and missing IDs, up to four heads and 65,536 positions. It does not apply the grouped adjoint inside the trained model, test FP64 history gradients or perform an optimizer update. A complete receipt can contain failed numerical checks and always leaves training unauthorized.

The [65K worker](../long_training/README.md) requires a qualified step 8,834 and a separate plan. It saves step 8,835, restores and replays 8,836, then stops for profile review at 8,954. A later approval can reach 10,882. [Subsequent widths](../staged_training/README.md) each require independent admission, restore, replay, profiling and a boundary decision. No existing worker selects this adjoint. The 94.7% allocator cap and 96.8% board-fraction ceiling in the continuation workers leave conditional feasibility. Counters require nonempty eligible mass observations with zero nonpositive, nonfinite and flagged coordinates for applicable arms. Dense attention arithmetic, full vocabulary CE, checkpoint placement and activation peaks remain independent constraints. Operator payload savings alone cannot guarantee a fit.

If new operator work is approved, use a **new immutable source pin and separate non-admitting receipt**. The following is a proposed scientific falsification sequence. No launch implementation is included.

1. A single isolated H100 suffices for an initial device-specific rejection test outside the frozen eight-rank qualifier. Keep at least its per-device preconditions and cap. Use synthetic two-head D=64 writes, full local history, BF16 K/V and FP64 logs. Four cuts of 32 positions with two cuts per replay group exercise two merges and a nested boundary. Include a distinct prefix, a shared write leaf, cross-cut hot pages, slot duplicates, invalid IDs, a truly zero upstream, and a ragged final cut as a separate case. Begin with K/V-only for the additive anchor. Include gated histories for the gated question.
2. Compare repeated native passes before comparing paired native and candidate passes. Save and check every output and gradient byte, finiteness, invalid zeros and untouched prefixes. Check an independent FP64 scatter oracle for K/V and factors. A native repeat mismatch, changed bits, unsupported sparse operation, nonfinite value, OOM or unexpectedly large allocator use stops escalation. A repeated-index CUDA atomic reduction can differ from CPU or from itself. Identical mathematical sums do not guarantee matching BF16 rounding. Keep inherited correction failures separate and visible.
3. Only after clean operator evidence, consider realistic 4,096-position cuts, the existing 65K grid and full eight-rank timing protocol in a reviewed release. Measure synchronization, launches, sparse scratch, resident peaks and host metadata. Check traced versus clean gradients, RNG, optimizer and step restoration under the actual policy before any proposed training integration. Never infer eligibility from the operator receipt. Keep the existing development and training gates.

## Reproduction

Run from a checkout containing this package and the baseline dependencies from integration revision `4ec9e786dfabcdb86998aca5f2bd7324831d6a622ff2e90a053ba3fbf6d483f4`. Each command below is local and requires no checkpoint, dataset or accelerator. Use a separate Python process for each report. The JSON includes the PyTorch build. Dispatch storage counts and rounding can vary by build.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q -p no:cacheprovider experiments/icml2027/joint_adjoint/tests
python -B -m joint_adjoint.run archive
python -B -m joint_adjoint.run correction
python -B -m joint_adjoint.run replay
```
