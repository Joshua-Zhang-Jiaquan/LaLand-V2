# Replaying the original CPU diagnostics after scheduler recovery

The [cycle-four source identity](../cycle_four/campaign.py) includes every Python module and shell script directly inside the reader package. The scheduler recovery changed the host review module. The original [copy-state training receipt](../copy_state/README.md) correctly refuses to load under this different identity, even when all neural weights and reader arithmetic are unchanged.

Use the isolated launcher for historical CPU measurements bound to the pre-recovery analysis source. The launcher checks each original package file against [the analysis manifest](files.json). In a private temporary directory, it copies the original [review module](assets/review.py) from commit `f5123c1ce9ed4f2f6ce8de3d417e9955c36f020bbac3eb51d7e3cc2997784770` along with the matching files from the current checkout. It refuses an extra module or a changed reader. A separate CPU process imports this snapshot first, with offline mode and one thread. Exiting removes the temporary copy. It does not change the host, its imports, live training files or any previously recorded digest. Do not use this snapshot for dispatch or training.

From the experiment directory, retain the documented experiment flags and private roots and insert `historical_reader` before the module name. For example, the [late transfer replay](../stable_transfer/ENTRY.md) uses the following call.

```bash
python -B -m historical_reader stable_transfer --root "$ROOT" --pilot "$PILOT" \
    --private "$PRIVATE" --pin 89c6dce8ea1392057f4ab52c6b0d72e3bc2fe9ececb18d8c837ba7cff6643655 \
    --receipt "$RECEIPT" --replay
```

The tests exercise the original early and late fit verifiers, strict failure on the new host identity, changed model files, links and added modules. The archive is an exact copy of the file at the earlier commit. The repository root can verify its origin independently.

```bash
git show f5123c1:experiments/icml2027/cycle_four/review.py | \
    cmp - experiments/icml2027/historical_reader/assets/review.py
```
