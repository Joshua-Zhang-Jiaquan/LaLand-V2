# How much neural context does a long continuation index need?

[Registered protocol](DESIGN.md) · [Final replay](../remote_endpoint/README.md) · [Earlier 262K comparison](../short_reader_262/README.md)

## Final F2 comparison at 10B positions

The [short neural window with the full index](TABLES.md) averaged **4.208736 nats per target**. It improved on the native 524K reader in all 20 English and Chinese pairs, saving 0.252249 [0.056242, 0.448256] with simultaneous coverage across the five contrasts. Against the full neural window with the same index the estimated gain was 0.018774 [−0.177233, +0.214781].

Only four pairs beat the local index. Removing the three largest gains against that control changed the mean gain from +0.107462 to −0.006062. Neither the buffered nor the exchanged control cleared its simultaneous threshold. The joint test therefore failed. This supports measuring the cost of a short neural path plus retrieval. It does not demonstrate that the oldest records help consistently or that the index is cheap to build.

## Setup

Use the same final F2 reader on the same 40 packed development histories. The archived long prediction uses 524,032 prompt tokens. The new short prediction uses 3,840. Both score the next 256 positions with the ordinary decoder, two memory queries and the trained copy head. An additional sparse predictor uses only accepted tokens. It never changes the neural writer, the neural scores or the training decision.

## What is different from the 262K comparison?

The final exchange replaces the first 258,048 tokens. It keeps a 4,096-token guard before the final 262,144. The smallest position difference between a scored target and a replaced successor is 265,985. The previous 262K stage used a different checkpoint, guard and length. Its loss does not enter these contrasts.

A mean gain over the full neural reader could arise because recent text is easier to predict after discarding old neural state. The buffer and swapped-prefix controls separately assess what the **oldest sparse entries** contribute. Agreement with both matters. Even a joint win would concern continuation prediction on these packed histories. It would leave speed, cost of maintaining the index, document-level reasoning and generalization unresolved.

## Reproduction

Work from `experiments/icml2027` with the project's Python dependencies. The generated tests require no training data or model files.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s short_endpoint/tests -v
~~~

After the [registered replay](../remote_endpoint/README.md) and a byte-identical check of its summary, place its public aggregate at `remote_endpoint/evidence/step-11778.json`. Use independently verified digests. Supply a fresh private directory outside the repository, the training mount and the previous archive. Use the [historical reader](../historical_reader/README.md) with the original dependencies.

~~~sh
score_local_endpoint() {
    python -B -c 'from historical_reader import launch
import sys
launch(["-m","short_endpoint",*sys.argv[1:]])' \
        --root "$ROUND_FOUR" --pilot "$PILOT" --private "$MATCHED_REPLAY" \
        --pins "$AT_11650" "$AT_11778" --checkpoint "$CHECKPOINT" --chain "$CHAIN" \
        --receipt "$MATCHED_RECEIPT" --expected "$MATCHED_AGGREGATE_SHA256" \
        --rows "$NEW_PRIVATE_DIRECTORY" "$@"
}
score_local_endpoint > "$LOCAL_AGGREGATE"
score_local_endpoint --resume "$LOCAL_RECEIPT" --replay > "$SECOND_AGGREGATE"
cmp "$LOCAL_AGGREGATE" "$SECOND_AGGREGATE"
~~~

The two archive receipts commit to different measurements. Use `--resume` with the latest independently witnessed local receipt to resume a partial capture. Each saved pair includes only two local trajectories. The primary replay already carries the full native path as channel 4 with zero-based indexing. `remote_length.run.checked_input` authenticates that replay, verifies the earlier comparison again and returns both the 262K and full paths. The new analysis takes only the latter. The second pass reloads authenticated scores and recomputes every sparse forecast, count, loss difference and interval. It does not run neural inference.

No case-level files, prompts, scores or page identities belong in the public tree.

After the four readers have verified window reports at both 11,650 and 11,778, render the public table with the standard library.

~~~sh
python -BS short_endpoint/table.py "$LOCAL_AGGREGATE" \
  --sha256 "$LOCAL_AGGREGATE_SHA256" --source "$MATCHED_AGGREGATE_SHA256"
~~~

This audit compares the two aggregate reports and independently rebuilds their code, gate and input commitments. It requires agreement on the native CPU full-view loss, its paired intervals, language means, the two training-side reference scores and the full-view numerical discrepancy. Verify the aggregate hashes separately before use. The public record does not contain individual histories, so exact resampling and causal posting checks require the authenticated private replay.
