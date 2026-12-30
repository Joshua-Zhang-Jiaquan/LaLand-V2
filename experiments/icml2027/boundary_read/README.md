# Last-token decoder intervention

This development diagnostic follows the [registered design](DESIGN.md) for S37 and S38. It asks whether routing with the complete visible key before predicting the first answer ID can affect generation. The previous [bounded lookup study](../query_multiprobe/README.md) measured page selection alone. No training, formal score, nomination or held-out panel uses this procedure.

## How the split works

1. The [worker](worker.py) checks the original training and evaluation code, public screen and lookup records, checkpoint sidecar, full step-512 payload, tokenizer and development panel. It rebuilds the projection buffers with the original local seed and loads the weights on CPU in FP32.
2. The [route builder](routes.py) commits 16,351 visible IDs with ordinary chunks. It compares the original pair with the exact-bucket implementation at the opening of the last block. It then computes four alternatives with the latest 16 visible embeddings over the same 1,019 old pages. The original recency page stays separate. Full cosine search serves as both an intervention and a check on bounded ranks.
3. Only after these choices are fixed does the measurement add the two privileged interventions. The [fork](kernel.py) changes only the selected pair, uses the original control's legality checks and commits one ID. It leaves the first 31 positions of the open block unchanged. The decoder calls the same greedy continuation used for the original controls. Decoding uses no teacher-forced answer tokens.
4. The [scorer](measure.py) first obtains the four predicted IDs and initial logits of every branch. It computes cross-entropy on the correct **first ID** and keeps the predictions and page pairs in private receipts. Repeated ordered pairs on the same history must yield identical predictions and losses.
5. The [analysis](summary.py) uses one stratified draw over all paired outcomes. NLL estimates are in nats. Binary and net-exact contrasts are differences of rates. The [review](review.py) independently enumerates page membership from bit disagreements, replays all 400 live decisions per model and reconstructs both primary intervals from prompt counts and sorted order statistics. It checks language-level hit counts and reports any differences between CPU split-prefill and published GPU native outcomes. Two incorrect strings can differ, so ID changes and changes in correctness have separate counts.

The extra lookup at a known boundary is an intervention. It violates the one-read-per-block resource constraint of the main models. The two location-based arms use privileged labels. The intact and removed histories always share an answer. A hit on removed text denotes the original **address** and carries no implication that the evidence is present.

## Reproduce

Use the same research environment as [the original replay](../query_replay/README.md). Set `PRIVATE` to an existing owner-only directory outside the checkout and inputs. Set `SLOT` to 37 or 38, `DATA` to the registered data root and `CHECKPOINT` to the corresponding step-512 payload. The worker checks its sidecar. Keep all receipts and case-level files outside version control. The shell variables `EXPECTED` and `COMPLETE` require independent digest readback.

~~~bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/boundary_read/tests
python -B -m boundary_read.worker identity --slot "$SLOT"
args=(--slot "$SLOT" --expected "$EXPECTED" --data "$DATA"
      --checkpoint "$CHECKPOINT" --out "$PRIVATE/boundary-$SLOT")
python -B -m boundary_read.worker preflight "${args[@]}"
python -B -m boundary_read.worker run "${args[@]}"
~~~

The worker uses an exclusive writer lock and a fresh directory. For interrupted work check the last independently logged `sealed unit` digest against the raw `progress.json` file. Use the same command with `--resume "$PROGRESS_SHA"` after the previous process has exited. After 40 pairs, compare the printed `complete` digest with the raw `complete.json` file. Run the following independent reviews.

~~~bash
python -B -m boundary_read.review "${args[@]}" --complete "$COMPLETE" --aggregate "$PRIVATE/a-$SLOT.json"
python -B -m boundary_read.review "${args[@]}" --complete "$COMPLETE" --aggregate "$PRIVATE/b-$SLOT.json"
cmp "$PRIVATE/a-$SLOT.json" "$PRIVATE/b-$SLOT.json"
~~~

The original CPU environment used PyTorch `2.8.0a0+5228986c39.nv25.06`. The worker identity includes the software versions. New runs have their own receipt digests because elapsed time contributes to the terminal receipt. For comparisons across runs, inspect analysis outputs and identities separately.

| Slot | Worker identity in the original environment |
|---|---|
| 37 | `91b8f08848bbd6b27098cf6d3f3d80741a341842bfa618e4fe6022f063272c8d` |
| 38 | `2d94a1b455c1645bd6cfe8144310b3468c7b1aafda06dfd6c612aebac92ee5c6` |

Eighteen generated tests passed twice, including sparse and hybrid native parity, branch-order invariance, unchanged historical keys and values, identical-score checks, direct membership enumeration, resampling, recovery and corruption handling. Both real checkpoint preflights passed. The measurements require separate terminal verification.
