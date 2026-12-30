# Hardware and scale evidence

## Eight-H100 synthetic restart

[The first distributed qualification](synthetic-restart.json) passed on eight NVIDIA H100 80GB HBM3 devices using the [one-shot launch path](../../../experiments/icml2027/confirmation_ops/README.md) and the [synthetic workload](../../../experiments/icml2027/confirmation_qualify/README.md) at commit `74f5866`. The private review matched the scheduler exit, log pin, evidence inventory, source manifest, command identity and independently reconstructed aggregate. The scheduler charged 32 seconds, 0.0711 H100-hours. Inside the worker, 13.85 seconds accounted for 0.0308 H100-hours.

* Eight distinct local gradient inputs led to synchronized gradients and optimizer states. Restoring the first snapshot and replaying the second update passed the loss, gradient and moment checks.
* All 144 rank, seed and shape combinations passed the placement and mask checks. The comparison covered 18,432 counter-generator words. The maximum absolute normal conversion error was 6.61 × 10⁻⁷.
* The model had 57,665 parameters and the teacher was synthetic. Four timing updates peaked at 1.59 GiB reserved. A nonfatal PyTorch kernel-cache warning occurred. Timing does not predict a 200M or 1B training job.
* Only the 16,384-position model forward ran. Longer shapes tested indexing, masks and noise. There was no long-context generation test, production qualification, approval of a training arm, or access to any sealed panel.

## Can the transfer pair fit?

The [case-free transfer projection](transfer-projection.json) enumerated 32 model variants using metadata only. Each of 207 cross-class pairs meets the size rule, with a maximum gap of 0.309%. Historical matrix throughput projects 1,063.9 H100-hours per arm before the reserve, or 2,659.7 for the pair including the reserve. The transfer allocation is 1,600. Under that estimate the first 524K exposure would come after 880.7 H100-hours per arm, beyond an 800-hour allocation even before other costs. Holding the packed rate fixed requires about 24,255 long-stage positions per second per eight-card node.

The projection is sensitive to actual streamed throughput. It does not establish a measured 1B limit. It also identifies native batch-eight serving cache limits for three conventional controls. The next decision requires measurements of the chosen execution paths, actual phase balances and the preceding confirmation evidence. The [dry reviewer](../../../experiments/icml2027/transfer_readiness/README.md) cannot authorize a transfer.

## Distance and claims

The [independent distance audit](../../../experiments/icml2027/distance_review/README.md) separates five depth bins beyond 262,144 positions. The replacement records in the current generator are 131,084 to 262,108 positions from their query. A positive remote original-key result would establish nothing about remote replacements. The audit used synthetic cases only.

## Memory and archive operators

The [eight-H100 synthetic run](MEMORY.md) passed 25 of 33 checks through 65,536 positions. The original K/V path remains in use. The report includes the numerical failures, wall time and additional allocation for each grouped archive shape.

## Checkpoint retention

The [21-screen scenario](../../../experiments/icml2027/retention_review/README.md) projects 976–977 GiB in additional fixed checkpoint tensors for a full four-finalist plan. Its [reproducible model inventory](retention-21.json) includes all 32 small and large model sizes. Additional protected saves and publication overhead need further space.

The [23-screen update](../../../experiments/icml2027/retention_review/README.md#space-remaining-after-23-verified-screens) projects enough tensor space through 200M confirmation at the December 29 measurement. For four finalists, completing the transfer pair would require about 155–380 GiB beyond that free space under the four modeled cases. The forecast excludes serialization and incidental writes.

## Streamed vocabulary conversions

The [CPU conversion study](../../../experiments/icml2027/stream_cast/README.md) reduced 614 table conversions to 16 on generated rows while retaining identical optimizer updates. The repeated two-rank Gloo check matched the same four original architectures. Vocabulary reuse retains 121.13 MiB at 200M and 242.26 MiB at 1B under the proposed policy. GPU speed, peak memory and training suitability remain unmeasured.

## Scheduler cost review

The [offline billing check](../../../experiments/icml2027/expense_review/README.md) reconciled 37 cached terminal receipts totaling 49.9089 H100-hours. The 46.1578 hours for the 23 screens are included. Three earlier pilot receipts and the provisional S33 endpoint lack terminal bills here. The subtotal is insufficient for an admission decision.

The [native training rehearsal](../../../experiments/icml2027/stream_update/README.md) used two CPU ranks with all 16 answer tokens on one rank. Five variants, including one using a random frozen teacher, matched on loss, gradients, model and optimizer through two global updates. Two fresh runs reproduced the same receipt. The 1B hardware comparison is implemented and remains unrun.

## How much speed is needed before the larger pair?

The [calendar review](../../../experiments/icml2027/calendar_review/README.md) adds serial calibration, checks physical replay cost and separates one-node from multi-node schedules. At the historical matrix estimate the 1B pair projects to 2,685 H100-hours and 169 hours with two free nodes. Long rows alone exceed the allocation. Under flat throughput and a 20% production reserve, both identical arms would need at least 24,565 streamed positions/s per eight-card node at the assumed packed rate. A 10% decline per doubling raises that floor to 34,583. Actual measurements, charges, stage checks and a robust matched exposure remain necessary. The [scenarios](calendar.json) are estimates only.

## Converting and padding vocabulary gradients

The [direct FP32 gradient probe](../../../experiments/icml2027/projection_grad/README.md) kept the same row cast reuse on both sides. In two independent two-rank CPU runs it reproduced the reference gradients, model and optimizer through two updates per variant. At full vocabulary dimensions, the CPU profiler measured 242.26 MiB and 484.51 MiB less allocated memory inside one vocabulary-view derivative at widths 256 and 512 respectively. The CPU allocation totals cannot establish a peak-memory reduction or higher H100 throughput.

## Does the final K/V size describe the serving peak?

The [native cache lifetime calculation](../../../experiments/icml2027/cache_lifetime/README.md) covers both the full prefill pass and a separate prompt followed by 256 generated tokens. At 200M, batch eight and 524,288 positions, dense, sparse and hybrid controls all end with 56 GiB of BF16 keys and values. The current full prefill needs at least 111.5625 GiB because the old and new states overlap. Dense serving retains still more versions and reaches a lower bound of 223.97 GiB. At 1B the final payload alone is 144 GiB.

These integer bounds apply to the named inference implementations. They exclude workspaces, model parameters and other caches. They reveal a constraint on the compulsory serving comparison, independent of whether a training job fits. A change of cache layout or prefill boundaries needs matched numerical and cost checks before it could supply evidence for that comparison.

## Can a reader avoid overlapping histories?

The [append-buffer comparison](../../../experiments/icml2027/resident_cache/README.md) reproduced all 18 native trajectories on short, generated CPU requests twice. With two tiny layers at 16,384 positions and batch one, the peak retained K/V at full prefill fell from 3.5 MiB to 2 MiB for all three controls. During generation the dense reader fell from 7.965 MiB to 2 MiB. Sparse and hybrid readers saved only 24,832 bytes each. The observation excludes temporary attention workspace and unrelated model state. A fixed-capacity request that ends early can waste space, and a fork can allocate another history. Hardware feasibility is open.

## How much of the archive must return to the reader?

The [selected-page experiment](../../../experiments/icml2027/page_staging/README.md) used generated CPU inputs. With the same 16K input, batch one and two tiny sparse or hybrid layers, the historical K/V read payload for 256 generated positions fell from 1,572,864 to 49,152 bytes. The prompt still required 1,089,536 bytes, reducing the saving over the whole request to 57.23%. Each unfinished block kept an additional 6,240 bytes, including IDs. This is a candidate for a later offload study. Actual host transfers, throughput and H100 capacity remain open.

## Does every S17 prompt need repeated prefix copies?

The [private S17 builder](../../../experiments/icml2027/packed_prefill/README.md) allocates each final merged archive once, consumes the lexical predecessor table only while privately owned and omits an unused historical state concatenation. The original summation order, prompt segmentation, branch states and generation are preserved on generated CPU inputs. Operator-level checks reproduced the measured write counts under three treatments of one-piece chunks. The less expensive option in logical writes can retain a larger final backing. The scheduled workers do not use this path.

## Deployment source rehearsal

The [historical check](../../../experiments/icml2027/expense_review/README.md#can-the-recorded-launch-code-be-reconstructed) rebuilt seven launch manifests from Git. A separate [source rehearsal](staging-311e582.json) used revision `311e582`. Both controller and worker resolved the same 668-file archive with SHA-256 `6c6c17dfc6a29d5fc7cb209192a198c9ff26870f5da6d2b4c153635eef27b37e`. Calibration, transfer and projection source checks passed. The S17-shaped 1B metadata model has 270 trainable tensors, 12,138,812,868 checkpoint tensor bytes and a lower bound of 16,184,559,176 bytes for model, gradients and optimizer. The CUDA version in the receipt describes the software build. The rehearsal ran on CPU with metadata tensors and no optimizer steps.

To repeat the staging check, use a clean checkout at the full commit in the receipt, the same runtime and a fresh scratch directory outside the repository with an empty `release` subdirectory. Keep CUDA hidden and CPU threads at one. First call `ops.controller.freeze(scratch, commit)` and `transfer_ops.campaign.release(scratch, commit)` from the checkout. The controller verifies the upstream branch. In a fresh process with only the archive's experiment paths and runtime dependencies on the import path, call `transfer_ops.campaign.release(scratch, commit, worker=True)`, `transfer_qualify.protocol.release(pin, assemble=True)` and `projection_profile.driver.source(pin)`. Compare the final dictionary with `archive` in the receipt. Verify every file with `sha256sum --check files.sha256` inside the archive. The rehearsal creates no authorization, reservation or scheduler request.

Worker access to the [second storage volume](../../../experiments/icml2027/transfer_storage/README.md) and the actual H100 profile remain open. No pair has passed the prerequisites for transfer.

## Activations and repeated matrix work

The [selective replay comparison](../../../experiments/icml2027/selective_replay/README.md) repeated 20 CPU settings. All 32 small BF16 training comparisons matched on scores and optimizer updates. On one fresh 4,096-position segment at 1B shape, retaining all layer and vocabulary activations removed 15.88% of masked and 16.16% of causal matrix work relative to reusing a single vocabulary cast. The sampled peaks rose from 20.05 to 40.85 GiB and from 20.59 to 42.99 GiB, respectively. The measured counts leave full-row memory, hardware throughput and transfer eligibility open.

## December 30 storage review

The [two-volume update](../../../experiments/icml2027/transfer_storage/README.md#december-30-capacity-update) at 04:39 UTC found 708.09 GiB free on the research volume. The larger four-finalist scenario leaves a margin of 97.36 GiB through confirmation, including temporary files. The 1B pair would still need separate storage under both scenarios. The [recomputed balance](storage-dec30.json) gives no guarantee of access on the training worker.

## Full rows at 16K and 65K

The [row retention study](../../../experiments/icml2027/row_retention/README.md) replicated 24 generated settings twice. Retaining CE and layer activations within each segment saved 15.88% of counted matrix work for the masked recipe and 16.16% for the causal recipe relative to cast reuse. At 65,536 positions the sampled peaks rose from 21.99 to 45.07 GiB and from 21.89 to 46.85 GiB respectively. These CPU shape traces support testing a speed versus memory tradeoff on hardware after the evidence gates. They establish neither training throughput nor 524K feasibility.

## First publication within the cost window

The [continuation clock review](../../../experiments/icml2027/crossing_review/README.md) reconstructed 18 matched screen histories twice. The median ordinary update was 1.262 seconds for the 14 masked recipes and 1.450 for the four autoregressive recipes. The median extra time at regular evaluations was 17.978 and 3.593 seconds respectively. Forecast evaluation, publication and restart costs explicitly, and use the first actual checkpoint crossing for comparison.

## Eight-H100 metered restart on December 30

[The second hardware check](synthetic-restart-v2.json) passed on eight NVIDIA H100 80GB HBM3 devices at commit `be50244`. The immutable archive contained 960 files. The [version 2 workload](../../../experiments/icml2027/confirmation_qualify/README.md) restored the first update and checked the second update with and without the matrix-work observer. Two offline reads reproduced the same aggregate and passed the controller's hardware check.

| Evidence | Observed |
|---|---:|
| Distinct local gradient inputs | 8 |
| Verified placement and mask cases | 144 |
| Counter generator words | 18,432 |
| Largest absolute normal conversion error | 6.61 × 10⁻⁷ |
| Fraction of allowed observer tolerance used | 7.27 × 10⁻⁷ |
| Matrix FLOPs on sampled update | 304,507,097,088 |
| Matrix FLOPs over six retained updates | 1,827,111,702,528 |
| Worker elapsed and peak reserved memory per device | 14.54 s and 1.59 GiB |
| Scheduler elapsed and bill for all eight devices | 41 s and 0.0911 H100-hours |

The model used 57,665 parameters, generated data and 16K sequences. The longer shapes exercised indexing and randomness only. PyTorch warned that the kernel cache directory could not be created. The check completed with caching disabled. This evidence supports the distributed restart and work counter for the tested release. It supplies no full-size rate, accuracy, long-context qualification or training approval. The [release tests](../../../experiments/icml2027/confirmation_ops/README.md) ran separately on CPU in a clean archive. The main group passed 3,761 tests and the five isolated test modules passed all 27.

| Reproduction pin | SHA-256 |
|---|---|
| Deployment manifest | `a8a741f7381d59ad127cfb7aff7e5ef55322e6d70cc4910f8a71f6607e9ebc32` |
| Worker completion file | `b8977ea2c8f4c89722c9eb5573336c7709a9984bd8307ba8c4fa3b0f1ab6d5bd` |
| Published aggregate | `723f88fb117cf5eab0d05304eb693c29b8f881832d0258f27ecca6b601d1ade5` |
