# When an address helps and when it misleads

[Verified aggregate](evidence/by-hash-2048.json) · [Design](DESIGN.md) · [Earlier paired intervention](../remote_cues/README.md)

Both F1 and F2 previously scored 1,888 development blocks from 236 documents at update 2,048. For each 32-token block, the native pair was selected from the 16K history. The alternative pair was selected from the last 4K and inserted into the **same** 16K reader. Each pair contains two 16-token historical pages. The query page remains visible in both conditions. The pointer can assign probability only to IDs on those two historical pages. It can assign probability to repeated IDs at several positions.

We independently recovered the registered 16K windows by matching each content digest, authenticated both private receipt chains and reconstructed 3,776 prefix-only lexical selections. Only then did we classify each target by its presence on the two selected pairs. The categories involving target IDs are retrospective explanations. An inference rule cannot use them.

## First target in each block

The gain is alternative-pair loss minus native-pair loss, in natural log units. A positive gain favors the native pair. Brackets give the 95% paired document bootstrap interval, resampling 59 documents in each domain 10,000 times at seed 42.

| First ID available on | Blocks | F1 gain | F2 gain | F2 gain with pointer disabled |
|---|---:|---:|---:|---:|
| Neither pair | 945 | −0.01229 | −0.01679 [−0.03096, −0.00403] | 0.00001 [−0.00607, 0.00590] |
| Both pairs | 801 | 0.00036 | 0.00715 [−0.03673, 0.05674] | −0.00350 |
| Alternative only | 57 | −2.28335 | −2.20153 [−3.02846, −1.47947] | −0.00191 |
| Native only | 85 | 3.09084 | 3.04447 [2.24928, 3.82105] | −0.02766 |

The 945-block comparison was the specified diagnostic. The F2 minus F1 difference was −0.00450 [−0.01465, 0.00548]. This comparison provides little basis to attribute the penalty to the extra F2 step. Even if neither pointer can produce the target, increasing total copy probability leaves less probability for the vocabulary. The trained head can therefore hurt on a plausible but misleading match. Of the 945 blocks, 22 had a remote four-token cue. Their F2 first-token address gain was −0.85974 [−1.20301, −0.56021], changing to −0.01484 [−0.09638, 0.05239] with copying disabled. This subset was identified after the outcome and is small.

## All positions

F2's first-position gain averaged 0.06523. Across all 60,416 target positions the gain was −0.00158. On the 103 blocks with a matching remote four-token cue the full-block gain was 0.18087. The same selected remote page contained that cue immediately followed by all four initial target tokens on 24 blocks, where the gain was 0.43035. On the other 79 it was 0.10508. Copying a single token or a shorter span can still help on these 79 blocks. With the pointer disabled the two estimates were −0.00561 and −0.00478. There is no evidence here for a comparable gain through the rest of the model.

The intervals are pointwise estimates on reused development data. The earlier paired report sampled document indices directly. This regrade uses multinomial document counts, so the draws differ while the estimands agree. Every reported parent point estimate was reconciled. No target-dependent condition is fed into the subsequent [confidence study](../block_trust/DESIGN.md).

## Reproduction

Use the same single-thread environment and private output roots as the parent study. The first command selects by document digest. The second independently reconstructs the original panel layout. Both require the published parent measurements and original private records. The implementation hashes differ by design.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--pilot "$PILOT" --root "$ROUND_FOUR" --private "$F1_OUT" "$F2_OUT")
python -B -m target_support.by_hash "${args[@]}"
python -B -m target_support "${args[@]}"
```
