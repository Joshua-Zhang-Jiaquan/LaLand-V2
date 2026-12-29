# Post hoc rank-protected reading for s17

This is an exploratory 16K development comparison. It uses one frozen
checkpoint, one copy head and the original four-pass greedy diffusion
generator. The intervention replaces a selected page for the scored block
only. It adds no training arm, model weights or vocabulary features.

## Execution

Use the native checkout at `a721636` first on the import path. The added
packages are `conditional_reader` and `bridge_probe` with its selector fixed at
`65609da`. The worker verifies the trainer and evaluator identities, the
three selector files and checkpoint checksum
`769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572`.
The release's own loader validates the receipt and model before inference.

```bash
export PYTHONPATH="$NATIVE/experiments/icml2027:$NATIVE/experiments/hl-block200:$ADDONS/experiments/icml2027"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider "$ADDONS/experiments/icml2027/conditional_reader/tests"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  --module conditional_reader.development \
  --data "$DATA" --checkpoint "$CHECKPOINT" --out "$NEW_DIRECTORY"
python -m conditional_reader.replay --run "$NEW_DIRECTORY" "$COMPLETE_SHA256" --data "$DATA"
```

The worker supports one through eight H100 ranks on a single node.
Use a fresh output directory. Retain the logged SHA-256 of the top-level
`complete.json` independently. The replay verifies source, inventory and
digests, reconstructs ranks and recomputes aggregate statistics from
private scores. With `--data` it independently recreates all CPU prefix
choices. Optional `--reference-run "$EARLIER_DIRECTORY" "$EARLIER_SHA256"`
also checks the live scores against an original `evaluation.lexical` receipt
containing the same s17 checkpoint, linked answers and single-key trials.
Replay performs no neural inference.

Only `000/aggregate.json` is intended for sharing after verification.
Keep `000/rows.json`, private paths and all panel inputs private. The test
suite creates its own generated arrays and temporary receipts.

## Intervention and controls

- Commit the exact clean history once. Earlier answers become part of the
  next clean prefix as in the frozen scorer. Never commit predictions.
- Build the protected pair from the same raw IDs on CPU. Check that the
  ordinary CPU lexical pair matches the native live selection exactly.
  Labels and role assignments are available only to scoring.
- When the protected pair changes, the existing read-only force interface
  substitutes that prefix-derived pair before partition, refinement and
  copy preparation. Verify additive background subtraction from the prior
  state excluding recency, both selected copy-ID pages and all valid slots.
  The copy head and reveal seed are unchanged. No oracle or permissive
  variant is generated.
- Each distinct branch prepares exactly one bank, shared by the four
  native reveals and subsequent causal diagnostics. Equal pairs reuse
  the live result. The CPU index, duplicate native lookup on changed
  queries, arithmetic checks and paired execution add work. These
  measurements supply no inference-speed estimate.

## Interpretation

The fixed linked panel contains 32 bilingual documents with 512 questions
and 1,999 answer tokens. The single-key panel uses 40 other documents and
the original, removed, latest and unrelated versions of each. All 672
query blocks are paired. A removed trial measures whether the original
reply is still generated. It has no correct supporting page.

Private records contain selected pairs and per-role ranks (1 or 2,
or 0 when absent). Public counts separate complete page recovery,
first-slot correctness, exact generation, stale answers and gains/losses.
An update requires only the new page. Stale rank and stale generation
are separate diagnostics. First-slot accuracy uses the initial masked
prediction. Whole-answer correctness uses deployed reveal order. Causal
and fully masked losses are token-weighted. Paired 95% intervals use
10,000 draws of whole documents within language and task strata.
Prior aggregate results informed this experiment. These development
results cannot establish held-out performance or justify scaling alone.
