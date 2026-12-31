# Can we run the neural model on 4K and search a larger index?

[Experiment design](DESIGN.md) · [Existing 131K comparison](../read_cost_131/README.md) · [Reader weights and scoring](../boundary_snapshot/README.md)

This is a frozen F2 development measurement at step 11,650 of cycle four. The central comparison holds predictions from the shorter neural computation fixed and changes the sparse history available to the continuation predictor. Even if the neural context can be shorter, the index still has to read and store the full prompt. The experiment has no training effect.

## What the outputs mean

Each of 40 histories supplies the same 256 observed targets under all ten policies. The two neural trajectories use the ordinary two-query reader with the pointer enabled. The index then sees either no history (native predictions), a local crop, a 131,328-token crop, the full 262,144 tokens or a reciprocal exchange of the oldest portion. Its posting order and causal probabilities are checked against a direct scan. The exchange changes only the index. A changed posting list can yield the same distribution when multiple successors have the same ID.

The five loss differences all compare to the short neural reader with a full index. A positive difference favors that reader. The intervals keep both directions of an exchange together. In particular, require positive simultaneous lower bounds against both the buffer and exchange controls to infer useful information beyond 131K. The first slot of each block is separate because each initial prediction has no prior token within its own block.

## Reproduction

Run from `experiments/icml2027` with the original dependencies. Synthetic tests cover native scoring, future-label changes, sparse order, ties, clipping, reciprocal pairing, uncertainty, resumed capture and rejection of corrupted records.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s short_reader_262/tests -v
~~~

Use the validated [historical reader](../historical_reader/README.md) on the training mount. Record independent hashes for the F2 boundary and gate chain. Require both the primary development evaluation and its 131K probe. Supply an empty private directory outside the repository. The only case-level files are stored there.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","short_reader_262",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" --pilot "$PILOT" --private "$PRIVATE_DIRECTORY" \
  --boundary "$BOUNDARY_SHA256" --chain "$CHAIN" > "$AGGREGATE"
~~~

Each complete pair emits a receipt on standard error. After interruption use `--receipt` with the last witnessed digest. To verify a completed archive, include both the final receipt and `--replay`. This reconstructs every sparse distribution and aggregate statistic on the saved neural scores. It does not repeat inference. Compare the resulting file byte for byte with the original aggregate. Neither command reads confirmation or test examples.
