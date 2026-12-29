# Context interventions on the development panel

The existing research and control readers already scored 4K and 16K text, and the original binding probes counted answers after evidence removal. This package adds a paired prefix-order intervention, causal loss on all four answer IDs under intact and removed evidence, and a guarded depth diagnostic. All results are exploratory. There is no confirmation or test reader.

## Scoring

* **Natural language.** Every condition scores the same final 256 tokens of 64 documents per domain across English, Chinese, math and QA. Short uses the last 4,096 tokens. Full uses the first 16,384. The shuffled condition permutes the first 12,288 tokens of that span as 96 intact 128-token groups. A fixed document seed determines the order for every model and depth. The final 4,096 tokens remain identical. A positive short-minus-full contrast means the long input lowers causal NLL. A positive shuffled-minus-full contrast means the original distant order helps. Truncation can also alter absolute positions and latent noise indices.
* **Controlled evidence.** Use the trainer's 20 fresh bindings per language on English and Chinese. Restore the original twelve-token source span for removal, keeping the query, target and other tokens fixed. Report four-token causal NLL, first-token loss, first-token accuracy, generated exact match and net exact. Each language has 16 trials beyond the last 4K and four within it. The prompt is committed at the original default seed 42 and the read uses the trainer's trial seed. The generated block is separate from teacher-forced answer scoring. These are controlled interventions on development documents. The natural text has no independent evidence annotations.
* **Decoder semantics.** Research AR uses the existing right shift and causal triangle. Standard AR controls use `hidden_causal`. Masked-block prediction clamps prior slots and holds the remaining slots masked. The copy path stays live. Answer loss uses `inference.continuation_nll` to advance one known token at a time. Perplexity and bits per byte use causal scores. Internal masked CE is reported separately for diffusion only.
* **Uncertainty.** Each marginal 95% percentile interval uses 10,000 document draws with replacement within each domain or language, equally weighting strata. Paired contrasts share the document draws. Positive loss decreases and accuracy gains favor the left model. Differences in intervention effects are left minus right. These intervals exclude training-seed uncertainty and carry no promotion decision.

## Depth diagnostic

With `--extrapolate`, one compatible frozen research model is measured at its trained depth and at eight latent state updates. Only tied deterministic or latent diffusion cells trained for one, two or four updates qualify. Eight rounds apply during persistent prefill, parallel suffix preparation and prediction. The reveal schedule, retrieval policy, copy head and parameters are unchanged. The read-only wrapper rejects injected diagnostics. Every rank checks complete parameter and buffer hashes and deterministic native and eight-round probe digests before and after. This extra diagnostic has a separate result and cannot enter a native comparison. The hash passes add host transfers.

## Authorized worker

Use the source snapshot that satisfies the original `evaluation.score_checkpoint.load` checks. Supply the prepared development root and a fresh, private output directory. Multiple native checkpoints are evaluated sequentially. The first is the reference for each later checkpoint. Omit `--sha256` only when relying on the existing sidecar commitments. The worker checks sidecars, embedded metadata, source identity, payloads, tokenizer and fixed panel.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
torchrun --standalone --nproc_per_node=8 --module context_dev \
  --data "$ROOT" --checkpoint "$CONTROL" "$CANDIDATE" \
  --sha256 "$CONTROL_SHA" "$CANDIDATE_SHA" --out "$NEW_NATIVE"
torchrun --standalone --nproc_per_node=8 --module context_dev \
  --data "$ROOT" --checkpoint "$TIED_MODEL" --sha256 "$TIED_SHA" \
  --out "$NEW_DEPTH" --extrapolate
```

Each worker uses all eight H100s. The reported worker interval excludes startup and final replay. Scheduler bills remain authoritative. Keep launcher logs separate. Preserve the completion SHA-256 independently.

## Private replay

Files named `private-NNN.json` retain per-document scores, indicators and one-way commitments for independent replay. They contain no prompt tokens or generated answers. Keep these files and the receipt private. The CPU replay recomputes all statistics, verifies the exact artifact inventory and rejects changes. An optional new destination outside the packet receives the aggregate-only result for review.

```sh
python -m context_dev.replay --out "$PRIVATE_DIR" --receipt "$COMPLETE_SHA" \
  --dest "$NEW_REVIEW_FILE"
python -m pytest -q experiments/icml2027/context_dev/tests
```

The Python entry points are `context_dev.evaluate(model, root, rank, world, checkpoint=sha, extrapolate=False)`, `context_dev.aggregate(parts)` and `context_dev.compare(left_parts, right_parts)`. Tests use synthetic tensors and numerical fixtures only.
