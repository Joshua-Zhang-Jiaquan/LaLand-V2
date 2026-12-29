# Test the selector under a shared retrieval budget

The [earlier comparison](../../../results/icml2027/screens/SELECTOR.md) allowed a second lookup for ID copying. This experiment uses the [same two-page route and K/V bank](../shared_reader/README.md) for the neural and augmented outputs. It adds no optimizer steps. The [design](DESIGN.md) freezes the development panels, two route conditions and four scoring cells. The protected index has additional search work, measured separately.

## Run a private packet

Use the approved S17 development checkpoint and existing training-only selector from the [frozen comparison](../chain_dev/README.md). Choose `generation` or `text` and `native` or `protected`. Use an empty private output directory per run. One command starts one CPU process. Keep all four runs separate. The version 2 digests below bind the measured software, checkpoint, selector, panels and runtime versions. The original partial trials stopped after 10 and 11 linked documents and eight and six text pairs respectively. All four new runs start from zero. No partial observations from those trials enter this comparison.

| Packet | Native | Protected |
|---|---|---|
| Generation | `9b3938a8237b28bcbbccfac3447f228f47fde2501233a1af3a8aab753375d4ca` | `6e6d25cb936c2759882852a45b999dede8ec0950caae2137428c88d14800a1f1` |
| Text | `87a3e0fea7620916c8a7823ba52391c6e2e5bfd44ae593cb666b48e5b1aa8c82` | `3c4d7c853a5c0ac31a61d8a9a92f835d2ce86f1d732f68d13b45ab3f9eac46fa` |

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m shared_dev.worker --kind "$FAMILY" --route "$ROUTE" --show-source
python -m shared_dev.worker --kind "$FAMILY" --route "$ROUTE" \
    --data "$DATA" --selector "$SELECTOR" --checkpoint "$CHECKPOINT" \
    --out "$PRIVATE/$FAMILY-$ROUTE" --expected "$APPROVED_SOURCE"
```

After a complete unit the worker publishes a new progress file and emits its digest. For a clean restart append `--resume "$PROGRESS_SHA"` with the most recent independently logged value. The worker checks the exact packet, previous item identities and source before continuing. A generation unit comprises a linked document or a complete set of six variants for one single-key trial. A text unit contains two documents and the same suffix at both context lengths.

## Review

Pass both final digests from worker logs and the original CPU reference packet for the same family. Use a fresh external destination. The verifier reads the same development panel, reconstructs page choices, addresses and counters, and reproduces the reference neural scores. The offline audit checks the original lexical neural scores on all 752 generated queries and 512 active-slot document sums. For natural text each active sum includes the first four positions per block across eight blocks. During the run, a second native scorer reproduces the sum across the other 224 positions for the first two documents in each of four domains at both lengths. These are eight of 256 documents, with the corresponding positive mass diagnostics. Reproducing all logits requires the private inputs and a complete independent rerun.

```bash
python -m shared_dev.replay --kind "$FAMILY" --data "$DATA" --selector "$SELECTOR" \
    --reference "$ORIGINAL_PACKET" \
    --native "$PRIVATE/$FAMILY-native" --native-receipt "$NATIVE_SHA" \
    --protected "$PRIVATE/$FAMILY-protected" --protected-receipt "$PROTECTED_SHA" \
    --out "$NEW_PRIVATE_AGGREGATE"
python -m pytest -q --import-mode=importlib \
    experiments/icml2027/shared_reader experiments/icml2027/shared_dev
```

Only the reviewed aggregate can leave private storage. Timing covers the whole CPU process from model loading through its last scored unit, including earlier partial runs on resume. Structural counters cover each preparation. Index and raw storage report maximum per-row payloads. These values exclude Python objects, scratch memory, retrieval-free denoising and the final vocabulary projection.

## Numerical audit

For any target the neural distribution retains at least half its mass. In exact arithmetic the increase in loss cannot exceed log 2. The original 1e−5 allowance for FP32 cross-entropy reductions failed on three of the first 48 lexical queries. The maximum observed excess in those queries was 2.718e−5 nats. The [earlier independent precision experiment](../selector_stability/README.md) measured a synthetic discrepancy of 8.29e−4 at this vocabulary size. The review now records every excess beyond 1e−5 and its maximum, checks the per-target mass ceiling, and reconstructs first-token NLL from the native score. The pre-existing 0.001-nat numerical tolerance applies to all three checks. A larger error blocks release. No scores are rounded, changed or discarded.

Both probability conditions require four reveal passes and finite vocabulary outputs at every reveal. The verifier reconstructs the first score from retained probability and gold support. For grouped losses the unknown allocation of total nonnegative neural loss limits what can be proved. A concave slot increment attains a minimum at a vertex of the simplex of loss allocations. Checking every vertex and the upper limit at zero gives necessary bounds on masked and causal totals. The natural-text review also checks the earlier [support bounds](../selector_stability/bounds.py). These tests detect inconsistent aggregates. They cannot reconstruct every retained logit.

## Historical comparison

The [paired audit](history.py) also compares the new protected mixture against the earlier two-route mixture on each original document. For generation it holds the copy address, token count and selector decision fixed. For text it holds observed support, mass, decisions and misses fixed. Reconstruct the older full text loss using the lexical sum on 256 tokens plus its recorded increment on the 32 active positions across all blocks. Require identical scores when every chosen page is unchanged. The comparison was added after the first partial observations and is exploratory.

S17 already has a learned copy head. Switching to the protected companion changes the exact K/V, the contribution excluded from linear memory and the native copy source together. The additional frozen reader directly mixes probabilities at the first four slots per block. With teacher-forced inputs the remaining 28 slots are unchanged by the mixture itself. Greedy reveals can propagate a changed prediction into later slots. Zero extra ID lookups for that reader still leaves 30–62 additional protected posting slots per block. The comparison supplies no speed measurement on training hardware.

Screen eligibility, nomination, training gates and independent validation remain unchanged.

Subgroup confidence intervals use columns of the same 10,000 document draws as the overall estimates. The first linked query uses the same document multiplicities as the other 15 questions. The six layouts and the net single-key contrast share one resampling of the 40 source documents. This convention applies to the historical contrast as well.
