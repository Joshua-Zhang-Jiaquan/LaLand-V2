# Post hoc frozen-reader measurement at 16K

This read-only diagnostic is separate from all training slots and deployment decisions. Use only the three completed development screens from [release a721636](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802). The reader has a [documented query-boundary failure](../architecture/tests/CONTENT.md). None of these comparisons authorize selection, scaling or promotion.

| Checkpoint ID | Live routing | Required training step |
|---|---|---:|
| s08-pointer-s42 | Exhaustive | 512 |
| s14-index-s42 | Indexed | 512 |
| s17-lexical-s42 | Lexical | 512 |

All require seed 42, 268,435,456 positions, 199,690,785 parameters, the same copy-enabled decoder and their pinned route settings. The release loader checks checkpoint and sidecar consistency, source identity, optimizer presence, model parameters and data inventory. Compare each checkpoint against itself. Architecture and supervision differences prevent attributing differences between checkpoints to the reader.

## Worker

Use a read-only checkout of the original release for all training and evaluation imports. The overlay needs only the new `content_reader` directory. Put the release first on the Python path. Set `FROZEN` to the root of that release, `OVERLAY` to the checkout containing this package, `RESULTS` to the checkpoint parent, `DATA` to the pinned block-data root and `OUT` to a fresh private directory. Run from the frozen checkout. The CLI has no scheduler or training action.

```bash
cd "$FROZEN"
export PYTHONPATH="$FROZEN/experiments/icml2027:$FROZEN/experiments/hl-block200:$OVERLAY/experiments/icml2027:$FROZEN"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
torchrun --standalone --nproc-per-node=8 --module content_reader.development \
  --checkpoint "$RESULTS/s08-pointer-s42/step-000512.pt" \
               "$RESULTS/s14-index-s42/step-000512.pt" \
               "$RESULTS/s17-lexical-s42/step-000512.pt" \
  --data "$DATA" --out "$OUT"
sha256sum "$OUT/complete.json"
```

One eight-H100 worker processes checkpoints sequentially in BF16. The frozen comparison filters remain FP32. Individual checkpoints may be measured separately using the same command and different private destinations. Record each root digest independently. A live `running` marker invalidates an output.

## Reader isolation and controls

For each query the release observer validates a single pair from the live route. Only the preceding complete page, the two selected historical pages and their validity masks enter the frozen reader. The model retains its ordinary recent-page and linear context. There is no extra page search, evidence injection, wrong-page or oracle arm. The original checkpoint, intervention and copy-off paths reuse the same prepared bank, prefix plan and reveal seeds. All three calls use the original decoder. The intervention changes conditional pointer scores only where the frozen reader has a non-flat distribution. The learned checkpoint gate remains in the model. The standalone pointer result is reported separately. It may abstain and cannot generate absent tokens.

There are three development panels.

- The fixed linked panel has 32 documents, 512 queries and 1,999 answer tokens. Only the current clean prefix is committed. Earlier answers become available after their positions, as in the release evaluator. Report causal NLL, masked NLL, first-token accuracy, exact replies, stale updates, gate strength, conditional support and standalone abstentions. The main linked number uses all queries. Also inspect first queries and the conditional subset in which every required evidence page was selected.
- The primary panel has 20 English and 20 Chinese documents. Compare original, evidence-removed, latest, unrelated, source-shifted and one-token-earlier queries. The last condition rotates the final completed page left by one while retaining the entire key and all historical bindings. Recompute the live pair for each changed prompt. Record whether that pair stayed identical. A separate standalone control rotates only the visible page while holding the original pair fixed. Neither condition supplies an oracle page. The source-shifted prompt is constructed by the existing development generator outside the reader.
- Language safety uses 64 documents in each of four domains. Score the same final 256 tokens at 4,096 and 16,384 positions. Compute strict causal suffix NLL, accuracy and all-masked NLL. The learned kernel identifies four destination slots with nonzero parameters and 28 with no training signal. Report all 65,536 suffix positions at each length, the 8,192 trained-slot positions and the other 57,344 separately. The worker requires identical original and intervened causal logits and masked losses wherever the frozen pointer abstains. A changed generated prefix may still affect subsequent free generation.

Counts of correct linked and binding replies are absolute. Paired exact and first-token differences are rates. The direction is named in each key. Lower NLL and higher accuracy are favorable. Resample complete documents 10,000 times at seed 42, preserving task and language strata for linked measurements, language for primary bindings and domain for language loss. Intervals are exploratory, conditional on one checkpoint per arm. A zero-width observed interval does not imply certainty. A gain on exact strings is evidence about this prompt and decoder, with no automatic implication for general language modeling, arithmetic or transfer.

## Receipt replay and privacy

Every numbered private subdirectory contains `rows.json`, `aggregate.json` and a completion marker. The root marker binds the index and each child marker. No rendered prompts, raw token sequences, answer strings or predictions are serialized. Per-case hashes, counts and scores still stay private. Keep the entire output private pending review. The aggregate-only matched review contains no case records.

```bash
python -m content_reader.replay --run "$OUT" "$COMPLETE_SHA256" \
  --data "$DATA" --matched "$REVIEW"
```

Omit `--data` to authenticate files and reconstruct aggregates without opening the development set. Supplying it additionally reconstructs the original prompt identities and checks their digests. Neither option reruns inference. For three separate jobs repeat `--run "$OUT08" "$SHA08"` and the corresponding flags for 14 and 17. Omit `--matched` for a partial readback. The matched output requires all three distinct checkpoints with identical panel identities, common recipe and scoring code. Use a fresh review path.

## CPU checks

These commands read generated fixtures and release source only. The worker and replay modules do not open any cases or checkpoints on import.

```bash
python -m pytest --import-mode=importlib -q \
  "$OVERLAY/experiments/icml2027/content_reader/tests/test_panel.py" \
  "$OVERLAY/experiments/icml2027/content_reader/tests/test_receipts.py"
```

The tests compare the original and copy-off results against the release evaluator for all three routing methods, compare all causal language slots in FP32 and BF16 CPU autocast, reconstruct synthetic score inventories, and reject altered files, unfinished outputs, incompatible checkpoints and changes at untrained slots. They provide no measured GPU runtime or real-panel result.
