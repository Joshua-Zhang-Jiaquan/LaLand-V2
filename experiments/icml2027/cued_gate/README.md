# Keeping remote addresses when a prompt contains a longer match

A punctuation-sensitive failure motivated a [second admission rule](DESIGN.md). The first rule required a contiguous four-token match to the exact visible suffix. In the arithmetic format a query ends with an operator after its key. The original rule redirected every previously successful question of that kind to a local window. The new rule additionally accepts an exact eight-token run anywhere on the most recent page when a selected distant page contains that run followed by at least one position. Neither decision inspects an answer or requires the task identity.

## Training coverage

The two policies were scored on [the same](../contiguous_gate/evidence/training.json) three [verified training packets](evidence/training.json). Each entry counts access to all required pages among two historical addresses. For a revision the newer entry suffices. Access says nothing about whether the reader uses the evidence correctly.

| Task | Queries | Native | Four-token suffix | Suffix or longer run | Changed pairs vs native with new rule |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 9,808 | 8,753 | 0 | 8,753 | 20 |
| Two-hop | 12,256 | 15 | 15 | 15 | 64 |
| Repeated span | 19,744 | 19,067 | 19,067 | 19,067 | 30 |
| Revision | 7,344 | 7,117 | 7,117 | 7,117 | 21 |
| Total | 49,152 | 34,952 | 26,199 | 34,952 | 135 |

The broader rule recovered all 8,753 lost questions with no paired losses against the original trained selector. The same check on the first query per document gives 2,221, 1,658 and 2,221 complete selections on 3,072 questions. Direct NumPy reconstruction used 1,536 cuts across 96 documents. Its role was to verify the sparse implementation.

## Development controls

Every ordered pair in the [512 linked questions and 160 independent retrieval trials](evidence/controls.json) was checked against a scalar reconstruction using only the visible prefix. The broader rule retained both operands for the 114 previously covered math queries out of 128. The four-token rule retained none. The broader rule changed only one of the 512 linked pairs. Native and broader lookups each found the repeated answer on 124/128 and the latest record on 121/128. **Neither retrieved both pages on any of the 128 two-hop questions.** The separate [adaptive second search](../routing_review/README.md) addresses a different bottleneck.

For each of intact, updated and unrelated prompts, all 40 retained the required page. The updated pair contained both texts on 40/40. In the removed condition, 19/40 address pairs changed. There is no required page there. None of these are generation scores.

## Reproduction

Use the original pinned training root and the unsealed development pilot. The two training scripts authenticate the same three releases. Run them separately. No checkpoints are needed for these address checks.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m contiguous_gate.coverage --training-root "$TRAIN_ROOT"
python -B -m cued_gate.coverage --training-root "$TRAIN_ROOT"
python -B -m gate_audit.controls --pilot "$PILOT"
```

For direct language scoring the two readers share the same clean prefix, then make separate address decisions and run the trained decoder. At 2,048 updates the complete [prior intervention](../remote_cues/DESIGN.md) is required. The old and new readouts must reproduce the corresponding first-token and 32-token means exactly for each block. The same check includes the pointer-disabled control.

```sh
args=(--root "$ROUND_FOUR" --pilot "$PILOT" --step "$STEP" --arm "$ARM"
      --expected "$CHECKPOINT_SHA" --private "$NEW_OUTPUT")
if [ "$STEP" = "2048" ]; then
  args+=(--source "$PREVIOUS_INTERVENTION" --pin "$PREVIOUS_RECEIPT")
fi
python -B -m cued_gate.development "${args[@]}"
```

Store every printed receipt separately. Use the last verified prefix with `--receipt` when resuming. Add `--replay` when regrading a complete set. At later registered steps short and native controls run in the same evaluation. No GPU timing or model-quality inference follows from the number of index probes.

See the [step-8,834 results and interaction](LATE.md) for the preselected F2 comparison.
