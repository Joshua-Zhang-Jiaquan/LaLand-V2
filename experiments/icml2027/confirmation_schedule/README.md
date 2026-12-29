# Fresh confirmation schedules

**Prototype only.** This package has no launcher, dataset reader or production hooks. It leaves the existing screen, finalist, trainer, evaluation and continuation releases unchanged. Run a new registration and end-to-end qualification before enabling it. No prior score, checkpoint or order receipt can be relabeled as evidence from this protocol.

## Audit

The original worker seeded a row with `logical_seed + 64 × step + slot` and read every release in the same physical order. The step index starts at one and the global slot starts at zero. Adjacent seed labels therefore shifted almost the entire key set by one slot. The published 10B schedule gives the following counts.

| Labels | Shared old row keys out of 329,776 | Shared proposed row keys | Updates assigned a different original batch | Rows at different logical addresses |
|---|---:|---:|---:|---:|
| 42, 43 | 317,998 | 0 | 11,670 | 329,654 |
| 42, 44 | 306,220 | 0 | 11,672 | 329,685 |
| 43, 44 | 317,998 | 0 | 11,672 | 329,675 |

The old latent path also had shifted aliases within one run. At 160 latent coordinates per token, row key 106 (step 1, slot 0) beginning 464,571 scalars into the row shared a sequence with key 1089 (step 16, slot 23) beginning at scalar zero. The CPU regression reproduces 2,048 equal consecutive values. These are properties of the address generators. They do not establish an effect size on learning or invalidate a measured loss.

## Proposed protocol

* Keep confirmation labels 42, 43, 44 and transfer label 45. Reserve four disjoint ranges of 2²⁰ keys per label for initialization, release permutation, corruption and latent noise. All keys fit within the low 31 bits. They are also disjoint from the historical row keys and screen initialization. Candidate and control intentionally share the pair's keys. Parameter names and shapes, fixed router projections and teacher target basis stay unchanged.
* Within each of 111 immutable training bundles, shuffle complete global batches, then shuffle the rows within each original batch. This preserves every parent batch's exact 75/25 ratio, domain and task counts, answer lengths and page bindings. Seeds may see those batches at different steps. The pair at a given seed has identical physical input membership and ordering even if its two decoders score different targets.
* The synthetic census verifies all 329,776 row addresses per run, comprising 247,332 plain and 82,444 linked rows over 11,778 updates and exactly 10B positions. It allocates no text payload. The final 16K batches at steps 8,833 and 8,834 have one update each in their releases, so only row positions can change there. No content-level deduplication claim follows from an address permutation.
* The registered `order` digest commits the inventory and actual ordered physical indices. It contains no seed tag. Recompute it from the complete schedule on every new worker. A change to the runtime's shuffle behavior must fail replay.
* The training latent generator uses Philox4x32-10 with a fixed 64-bit key, a distinct subsequence per logical row and a four-word counter addressed by absolute latent coordinate. Its conversion uses the historical clipped inverse error function. A valid training call requires unique keys from the same scheduled update. A lookup therefore stays invariant under streaming, rematerialization and rank regrouping. Disjoint addresses allow matching by design. Coincident individual floats are possible. Statistical independence across models, datasets or endpoints still requires scientific review.

### Prospective order commitments

| Phase and label | SHA-256 of realized order |
|---|---|
| Confirmation 42 | `99b17b43ec9ba5df1a673c05116f13105c520a377d61d6f2707630ba926d2a5f` |
| Confirmation 43 | `ab4aefd1685c361807a456c2ec08dbe3157e44a56c2370c328bee1ad595205a1` |
| Confirmation 44 | `c4654b3088419c320951b67f67d4508fb962889832e4196f4af19da5a9fc0173` |
| Transfer 45 | `6e3b12498b23b83846a88f6db3c15990c5ae6a1afe0e7b002ef57d69e1c2bd96` |

Transfer support describes the indexing only. Transfer still needs its separate scientific and operational clearances.

## Integration review required

1. Publish a separately reviewed parent admission version. Replace the legacy label-based `phase_d_parent.roster.order_id` there with `plan.order_id(Schedule(phase, logical_seed))`. Commit each `plan.receipt` to the new roster, source manifest and every training and recovery receipt. The existing trainer identity alone does not cover this package. Independently verify the case-free intent before calling `plan.bind`.
2. Use `schedule.root("initialization")` to seed model construction on all ranks. Retain `recipe.seed` as the logical label in registrations, metadata and pair checks. Start these newly registered runs from scratch. Keep the existing teacher and projector seeds.
3. Verify each original training release with the frozen inventory and payload checks first. Then construct `runtime.OrderedBundle(schedule, start_step, original)`. Use the same view for row selection, packing, `runtime.inputs` and `Targets`. The view exposes the original tensor shape, with payload access only through the ordered getter. The unmodified evaluation path must keep its original data sources and RNG.
4. Pass the returned training subsequences to the student. In a prospective model release, choose `latent.gaussian` only for the explicitly enabled training path. Preserve the existing function during validation, serving, teacher extraction, screens and historical replay. No process-global patch belongs in a worker. This package's tests temporarily replace the function in one synthetic CPU process.
5. Apply the same bound schedule at every width and on every resume. Verify the per-run order, stochastic receipt, trained source and optimizer cursor before reading a new batch. Reconstruct a release directly from its start step. Never continue a legacy checkpoint under a different schedule. Include the registered order and normalized variant in confirmation histories.
6. Qualify the future release on the intended hardware before any new confirmation run. Compare integer words to the CPU oracle, check finite floating-point noise and gradients, restore the second update, and measure memory and speed with the actual replay policy. Eager tensor operations in the reference Philox implementation may add substantial integer traffic. CPU validation establishes neither CUDA parity nor a throughput improvement.

## Reproduce the synthetic checks

Use the approved frozen dependencies from `a6a18054ff59` and this package. The ATen check requires a local C++17 compiler and the installed PyTorch headers.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m confirmation_schedule
python -m pytest --import-mode=importlib -q experiments/icml2027/confirmation_schedule/tests
```

The independent ATen oracle matched 4,080 integer words across 60 cases. A fixed 1,048,576-value CPU sample had mean 0.000728, sample standard deviation 0.999561, third raw moment 0.000204, fourth raw moment 2.997359 and maximum absolute between-row correlation 0.003899. Tests also cover the endpoint offsets, original shifted alias, AR and masked training labels, both packing layouts, local and persistent state, FP32 and CPU BF16 checkpoint replay, and a miniature AdamW restart. No GPU or private split was accessed.
