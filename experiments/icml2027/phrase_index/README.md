# A fixed-size index under recent partial matches

The [registered synthetic comparison](DESIGN.md) isolates the two jobs of sparse retrieval. Can a useful page enter the candidate set, and will it win one of the two final slots? Each arm gets 2 MiB of direct postings, 6 MiB for the same guarded bridge and a separately allocated 2 MiB raw archive. The comparison reuses storage and clears the direct table between layouts. It never merges their nominations. The new layout can also run as a standalone [incremental index](index.py).

The [panel builder](panel.py) verifies all [16 family digests](commitments.json) before yielding the first prefix. An independent construction produced the same 16 digests. One family has 315 short and 630 extended prefixes. The four arms therefore make 60,480 decisions on 15,120 prefixes. A fresh process repeats them with different batch and append boundaries. The two output files must agree byte for byte, including a digest of all direct slots, candidates, lexical pairs, bridge pairs, protected pairs, support choices, proposals and acceptance decisions.

The [independent audit](oracle.py) reconstructs every direct posting using raw history, a separate polynomial implementation and a reverse scan. It recomputes both rankings, fallbacks and the protection rule. The original guarded bridge pair is shared. The audit checks that pair's identity across arms and does not reimplement the bridge search. The original weighted cell also has to reproduce [the prior reader](../bridge_probe/conditional.py) on every prefix and [the published short counts](../../../results/icml2027/screens/layout-panel.json) at every offset and shift.

The selector sees the last 16 visible IDs, two protected pages and their positions. The frozen [signature rule](../signature_gate/README.md) receives the same observations as before. The scorer independently checks the integer decision and retained support. An acceptance would route to the protected bank with copy enabled. A decline would keep the lexical bank. No neural answer generation is run.

## Reproduction

Use the repository root with the same CPU dependencies as the original signature study. The two private fit files must be separate reproductions of the pinned fit. Keep them, the selector and a new private output directory outside the checkout. No text packets, raw documents or checkpoints are needed. The identity covers code, fit hashes, input commitments and parent records.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/phrase_index/tests
pin=ae2da5c2e4bd702103cc7441a1a876d4544cd645842d5fe6664e55c05b7d3831
test "$(python -m phrase_index.worker identity)" = "$pin" || exit 1
python -m phrase_index.worker manifest --expected "$pin" || exit 1
for m in single stream
do
  python -m phrase_index.worker "$m" --expected "$pin" --out "$PRIVATE/phrase-$m" \
    --selector "$SELECTOR" --gate-a "$FIT_A" --gate-b "$FIT_B" || exit 1
done
cmp "$PRIVATE/phrase-single/summary.json" "$PRIVATE/phrase-stream/summary.json"
```

The single-append worker uses batches of eleven. The incremental worker splits each prefix into two appends and uses batches of seventeen. Both seal a private hash chain after each completed family. Only resume with `--resume` and the last printed digest after verifying it against the final complete family file. An incomplete or inconsistent directory must fail. Keep family files private.

## Reading the aggregates

* All counts in the seven condition tables use 720 queries. For indirect links, `lexical`, `protected`, `joint` and `support_complete` require **both** the key-to-alias and alias-to-reply pages. `lexical_reply` requires only the latter. A correct four-ID proposal can be derived from the reply alone. `accepted_exact` additionally requires the unchanged gate to accept. Missing cases have no true reply page. An unsupported commitment is a full proposal on a missing case. Its accepted subset is reported separately. Undefined conditional accuracy is null.
* All paired changes are fractions. The posting effect compares P1R0 with P0R0, and ranking compares P0R1 with P0R0. The interaction is P1R1 minus P1R0 minus P0R1 plus P0R0. The primary direct contrast resamples entire families. There are only 16 independent families, with dependent layouts within each.
* Work totals are for one method on 5,040 prefixes per context. Divide by `cases` for per-prefix means, including persistent byte fields. `candidates` counts distinct nominated lexical pages before filtering. `staged_pages` combines lexical and bridge candidates and four protection inputs including repeated reads. `posting_slots` includes the bridge. `count_reads` counts its frequency probes. Each insertion counts one update per distinct band, bucket and historical page. R1 compares nine windows on each side per direct candidate. The counters exclude the audit, temporary arrays and other methods. They do not measure wall time, peak process memory or accelerator throughput.
