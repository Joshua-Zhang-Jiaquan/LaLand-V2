# Trained query comparisons on 131K training histories

[Design and limitations](DESIGN.md) · [Reference F2 capture](../source_131/README.md) · [Precision and alignment controls](tests/test_capture.py) · [Paired statistics](effects.py)

F1 and H1 were trained with one query. F2 and H2 were trained with a second query and a gated update from the change in evidence. Keeping only the first query of a two-read model at evaluation cannot recover a model trained with a single read. The trained comparison includes the entire learning trajectory. Differences between flat and hierarchical readers include differences in where they spend their compute.

## Scoring

This is an exploratory CPU diagnostic, separate from worker scoring and all confirmation sets. Use only the two checkpoints and ordered training histories in the design. The first eligible training packet opens at step 11,395. The aggregate uses two earlier weights from each arm. It requires 36 complete reciprocal pairs at each snapshot, including both directions. Preserve the frozen F2 captures. The other six captures must match their ordered lexical addresses.

For any trained two-query reader T, let T₁ denote its one-query prediction. Let S be the corresponding separately trained single-query predictor. For any input, NLL(S) − NLL(T) equals the sum of NLL(S) − NLL(T₁) and NLL(T₁) − NLL(T). We use this equality at each target on the short, intact and exchanged histories. For relative gains the sign changes so that positive always favors T. The paired gain in extra context measures the difference between the readers' 65K minus 131K losses. All three terms can include changes in the copy head. The same decomposition is also computed with copying disabled.

The private arrays are ordered by pair, recipient, view (short, intact, exchanged), treatment (trained or one query), copy path (active or disabled), and target. The translated short addresses and both full address lists must agree with F2 at each block. The first pair per domain also uses a separate, unshared full prefill and verifies the explicit one-query setting. Disabling query two must leave both one-query models unchanged in every comparison.

## Reproduction

From `experiments/icml2027` set up the [original reader](../historical_reader/README.md). Verify every boundary and gate commitment independently. Use one CPU thread. The new archive must be empty with mode 0700 and reside outside the repository.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider reader_transfer_131/tests
python -B -m reader_transfer_131.capture --root "$ROUND_FOUR" --pilot "$PILOT" \
  --arm "$ARM" --step "$STEP" --boundary "$BOUNDARY_SHA256" --chain "$GATE_CHAIN" \
  --f2 "$REFERENCE_ARCHIVE" --private "$NEW_ARCHIVE" > "$SUMMARY"
~~~

Repeat for F1, H1 and H2 only after verifying their gate at the corresponding checkpoint. The capture prints a receipt after each durable pair. Resume with `--receipt` and the last witnessed hash. Add `--replay` to reconstruct the full summary from that terminal receipt. Neither command changes a model. Keep all per-target files private.

Use `python -B -m reader_transfer_131.report` with the same root and pilot arguments. Supply the two F2 directories in chronological order to `--reference`. Repeat `--record` with an archive and its summary for F1, H1 and H2 at 10,882, then for those three readers in the same order at 11,394. Supply all six independently witnessed summary file digests in that order to `--witness`. It replays all records, checks F2's original signed estimates against the independent public study, and reports the two snapshots and paired changes. It never approves a model, a new experiment or a training transition.

For the generated CPU allocator control and its memory tradeoff, see [host measurements](ALLOCATOR.md).
