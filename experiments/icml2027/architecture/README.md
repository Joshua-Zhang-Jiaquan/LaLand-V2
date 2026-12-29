# Prefix-conditioned block memory

This package inherits the unmodified [block pilot](../../hl-block200/model.py). The default 200M spec loads the length-adjusted pilot with strict state dictionary matching. All parameters are initialized afresh unless a checkpoint is explicitly loaded. The tests use artificial tokens and randomly initialized weights.

From the repository root, use one CPU thread for the checks.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments/icml2027/architecture/tests
```

## Interface

```python
import architecture

cfg = architecture.preset(
    "200m", memory="gated", correction="surviving",
    retrieval="indexed", supervision="both",
    refinement="deterministic", rounds=2, location="persistent",
    decoder="diffusion", hierarchy=True,
)
net = architecture.build_model(cfg)
```

The example combines options to demonstrate the API. It has 200,574,112 unique parameters. The baseline has 199,635,840. The corresponding 1B preset starts at 1,011,708,416. Recount each ablation with `net.owners()`. Equal parameters alone do not ensure equal training or generation cost.

- `preset("tiny" | "200m" | "1b", **options)` returns a frozen dataclass. Save the complete configuration with `dataclasses.asdict(cfg)`. Load it with `build_model(saved_dict)`.
- `corruption(ids, answers, seed, decoder=cfg.decoder)` creates one batch of masks, steps and weights. Draw with distinct, recorded seeds per logical stream. The AR arm uses all plain targets, including the learned first-position prior, and all answer positions on linked rows.
- `net(ids, mask, t, weight, evidence=..., teacher=..., seeds=...)` returns weighted CE sums per row, routing means per row, mean background mass and state auxiliary means per row. The trainer applies global normalization. The optional packed policy is `(keep_encoder_layers, ce_chunk, retain_logits_below_GiB)` for up to 16K. The default streamed path checkpoints 4,096-position segments in groups of 16.
- Supply evidence as absolute zero-based page IDs in a long tensor of shape `[B, N/32, 2]`. Use `-1` for absent labels. Attach labels only at answer blocks. For an offset `j`, the page is `j // 16`.
- Latent diffusion training needs `extract_teacher(frozen_teacher.eval(), ids)` of shape `[B,N,teacher_dim]`. Use a checkpoint pinned to the training release. The default teacher width is the student's width. The teacher can be the historical pilot. Only velocity regression consumes the detached targets.
- For evaluation, use `net.eval()` and `torch.no_grad()`. `state = net.commit(ids, seeds=seeds)` consumes aligned clean blocks. `net.predict(state, prefix=prefix, seed=seeds, return_state=True)` returns logits for the first unknown slot, completed block including prefix, two selected page IDs, final background mass and the updated state. Prefix width is 0–31. Omit `return_state` for the four-result interface or use `generate=False` for scoring only. Keep the same per-row seeds throughout a persistent diffusion stream.

## Hypotheses and controls

**Memory.** Clean 16-token pages contribute positive-feature matrices with a final mass column. At page j the shared writer commits one recurrence update

```text
S[j+1] = f[j] * S[j] + w[j] * phi(K[j]).T @ [V[j], 1].
```

Each feature gate scales its values and mass together. Disabled gates are one. Choose `memory` from `additive`, `forget`, `write` and `gated`. The lower bounds of the learned gates are 0.8 for forget and 0.0001 for write. The scan uses 64-page tiles and FP32 matrix states. Scalar log prefixes use FP64 to preserve recent decays over long contexts. Count calibration remains independently controlled by `adjusted`. The original clean encoder keeps its own additive linear history.

At boundary p only pages strictly before p are available. The latest page is read exactly alongside up to two selected older pages. The `surviving` correction sets aside the most recent write and subtracts each selected write multiplied by its write gate and every subsequent forget gate through p−1. Zero remaining pages yield exactly zero background. The `uncorrected` control retains the full state and duplicates exact historical contributions. The additive-only `subtract` control removes all exact pages in one contraction. Unscaled subtraction with learned gates would corrupt the mass.

The `evicted` control places only evicted pages in a delayed recurrence. It adds each unselected resident write with its surviving coefficient. This avoids subtraction and bounds the resident archive to `resident_pages` (16 by default). It also restricts exact retrieval to those residents, which changes the candidate set. Compare subtraction and eviction on identical forced resident pages for numerical checks. Very small surviving mass can still disappear under direct FP32 subtraction.

**Retrieval.** `exhaustive` retains the pilot scan of all complete 128-token regions, top four plus the open region, then fine ranking. With eviction it directly ranks the bounded FIFO. `recent` uses the three latest pages in total. `none` retains the linear state and disables all historical exact pages. The decoder retains local attention in every arm.

`indexed` uses four independent sets of 12 random hyperplane signs. Each bucket retains 17 int32 IDs to permit exclusion of the latest page while matching up to 16 older IDs per table. A parallel segment sorts only its own codes and uses strict prefix bounds. Live reads deduplicate at most 64 probes and fill fewer than two available matches from recency. Rank by cosine, shortlist 16, select two. The index holds 1,114,112 bytes per stream. It is independent of sequence length. The underlying K/V, routing-key and decay archives grow with length. Functional chunk merging and gathers also have a length-dependent cost. The host option stages K/V and surviving-write factors on CPU for inference, leaving routing keys and the hash index on the model device. Measure end-to-end cost before claiming a scaling advantage.

`retrieval="lexical"` with `supervision="none"` and `archive="device"` uses [boundary-weighted prefix overlap](LEXICAL.md). Its 62 posting probes nominate at most two historical pages for exact reads. It shares the raw token archive with the optional learned copy head. The historical learned router remains frozen for checkpoint compatibility. See [source-slot sensitivity](RANK.md) for an important negative control.

`supervision="gain"` uses detached greedy improvement labels on the shortlist. `evidence` adds missing positives to a separate contrastive loss with hard and evenly spaced historical negatives. `both` sums the two independently normalized means. `none` freezes the discrete router. The training-only positives never alter the candidates read by the model.

**State.** `refinement="none"` is a single pass. `deterministic` repeatedly applies a gated linear-attention mixer over 32 prefix-conditioned latent slots. `diffusion` starts at reproducible Gaussian slots and integrates a cosine velocity path. A disjoint training branch uses a fixed projection of frozen clean teacher activations. Choose `rounds` from 1, 2, 4 and 8. The tied cell supports depth extrapolation. Untied controls train separate cells at each depth. No round can write to the page bank.

The `local` arm discards latent slots after each block. The `persistent` arm also mixes the pooled refined proposal and completed clean tokens into a diagonal affine carry. The decoder sees only its exclusive prefix. Proposals are independent of that carry, which permits a parallel scan. Use `return_state=True` to commit generated text once while reusing the proposal.

**Decoder.** With `hierarchy=False`, all former H layers join the L stack. Clean page features come directly from normalized embeddings. The multiset of layer widths is preserved. `decoder="diffusion"` uses four token reveal levels. `decoder="ar"` uses right-shifted inputs, a learned start symbol, triangular local attention and a causal visible-count calibration. Both share the vocabulary and prefix memory. Match suffixes and compute separately from masked CE.

## Diagnostics and evidence limits

Pass a mutable `diagnostics` dictionary to `prepare` or `predict`. It returns absolute page IDs under `candidates`, `shortlist` and `selected`. Only the unrestricted exhaustive router reports real coarse region selections under `regions`. Other arms report the first four distinct regions induced by their fine shortlist.

- `force` supplies two unique earlier page IDs or padding per block, excluding recency. It is an oracle intervention.
- `no_sparse` drops all exact historical pages and restores the full background. `no_linear` drops the shared plan read and linear decoder partition. It leaves the encoder and earlier committed features intact.
- `shuffle` rotates values within each historical exact page after exclusion, preserving keys and the background.
- `rounds` overrides tied depth for evaluation. Apply the same override to persistent prefill and generation.

The tests cover explicit FP64 exclusion, collision-heavy index replay, strict legacy packed gradients, stream checkpoint recomputation, the eight hierarchy/decoder/state combinations, training-only labels, seeded diffusion, and one selection plus one clean write on generation. They establish implementation behavior on synthetic CPU cases. H100 throughput, long-context recall and learning quality require independent measured runs.

See [packed path measurements](PROFILE.md) for CPU reproduction, archive scaling and the proposed H100 qualification policies. With a single stack, the retained layer count applies to former encoder layers now at the front of the decoder.

## Optional selected-page copy read

The repair is one extra switch on a research arm. `copy_dim=0` is the default and creates no new trainable tensors, token archive, vocabulary projection or sampling work. `copy_dim=64` requires a sparse route. It adds 54,945 parameters at 200M. Store the complete config with the new release. Old weight dictionaries remain strictly compatible when the head is disabled.

The activated head reads only the two selected older pages. The latest automatic page stays in the normal exact partition. Each selected address uses the existing value projection plus a learned source embedding. A projected final hidden and learned destination slot score the 32 source positions with an additional learned slot-pair bias. A learned scalar gate mixes the ordinary vocabulary distribution and the sum of pointer probabilities for each token ID. Its initial value is 1%. All positions start with the same prior gate. No answer offset or evidence label is available to this selector. If no valid source exists, all probability comes from the vocabulary head.

Training computes the mixture likelihood for the target only. Source keys are prepared once, after routing and background exclusion. They are reused across every decoder reveal. The copy read never changes the recurrent state, latent carry, retrieved pages or correction formula. Each committed token adds one int32 ID to the archive, totaling 2 MiB per stream at 524,288 positions with full retention. Host and FIFO settings follow the exact archive. The shuffle intervention keeps keys fixed and rotates the copied token IDs with their corresponding values.

- Use `model.score_slots(h, bank, selection)` for evaluation. With the head active and a prepared pointer bank it returns normalized log probabilities. Selection accepts an integer slot, a Boolean mask or a tuple such as `(slice(None), 0, k)`. Use the full block hidden tensor as input.
- `predict` applies the mixture to first-slot scoring, greedy generation and sampling. `diagnostics={"no_copy": True}` disables the projection and mixture for that read.
- `model.logits(h)` and `score_slots(..., copy=False)` return vocabulary-only logits. Compare distributions after applying log-softmax where required. `architecture.load_without_copy(config, weights)` builds a strict evaluation model with the copy weights removed for paired rescoring.

Tests include independent duplicate-token probability sums, masked padding that shares a valid token ID, empty history, causal perturbations, partial prompts, checkpointed replay and a small artificial position-learning check. That last check only establishes that token CE can train the pointer. It does not establish useful retrieval or language gains.
