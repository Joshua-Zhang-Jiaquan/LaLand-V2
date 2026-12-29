# S24 persistent-latent seed sensitivity

This optional diagnostic covers only the 16,384-position development panel of `s24-latent-persistent-s42` at step 512. Its [one-shot operations configuration](../configs/score-seed.json) requires the S24 step-512 report and binds both the report and the development results before allocation. It has no training writes, promotion decision or finalist-selection role. Preserve the original results even if the aligned condition looks better. A single trained checkpoint cannot measure training-seed variance.

## Frozen endpoint

The required historical training identity is fixed by the following values.

| Field | Required value |
|---|---|
| Training release | `ebdcad00e9cfa5adfda921433c6fbeea4f4de9b0331c2f70b8ae236fec4689d0` |
| SHA-256 of its files.sha256 | `03e632bba99bb0ea70c31db5d57fa6c1a504a58e439230359cb0aace443c3990` |
| Native research source identity | `cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284` |
| Parameters and consumed positions | 200,301,025 and 268,435,456 |
| Training seed and world size | 42 and 8 |

Supply the exact checkpoint byte digest from the independently retained training receipt. Keep the byte digests of the original report and original development record separately. The worker requires the adjacent `step-000512.json` and `dev-512.json`, plus the `ops.report.research` report named `s24-latent-persistent-s42.json`. It checks the registered campaign spec, recipe, architecture, endpoint, release, time and independently reconstructed original aggregates. The frozen loader authenticates the checkpoint bytes, embedded metadata, optimizer presence, weight types, model state and training inventory. The placement hook and model constructor receive the same device. The observer runs separately from the archived training release.

## Paired design

- **Linked answers** use the original 32 bilingual documents and all 512 queries, totaling 1,999 answer tokens. For zero-based query `q`, use `r = 210000 + 10000 * language_index + 100 * document_number + q`. The historical branch commits each new clean piece once under the default seed 42. The aligned branch starts with empty state for every query. It commits every preceding piece with `seeds=r`, including earlier clean answers, preserving precisely the original cuts. Both branches call the registered learned read and answer scorer with `r`. Full candidate lists, shortlists, induced regions and ordered selected pages must match before either scorer receives the target.
- **Single-key probes** cover 20 English and 20 Chinese documents. Within each document `r = 9000 + 20 * language_index + document_number` holds across original, removed, latest and unrelated conditions. Both predictions use `seed=r`. Historical prefill uses 42 and aligned prefill uses `r`. All four lexical routes must match. The original first-token NLL, exact recovery, removed control, net recovery, stale, update and unrelated outcomes retain their registered meanings.
- **Language suffixes** already use the same default seed throughout. There is no suffix forward pass. Current measurements cannot establish a change in general language modeling.
- **Cost** is bounded by 32 incremental historical linked prefills, 512 fresh linked prefixes and 320 single-key prefills. At most 14,128,128 clean positions are committed across the whole job, excluding scoring and repeated read operations. The output reports actual prefix counts and latent differences.

All historical linked answers and single-key rows must exactly reproduce the published endpoint. A mismatch aborts publication. Rows travel only in memory. The aggregate reports aligned minus historical differences and descriptive 95% percentile intervals over 10,000 paired document draws with seed 42. The linked estimator reuses the campaign analysis and stratifies by language and task, preserving all 16 queries within a document. Causal and masked losses weight answer tokens. First-token losses and success rates weight answers. Stale response rates include update examples only. The single-key estimator stratifies by language and depth bin, preserving both documents per bin and all four conditions per document. Absolute probe values are rates, except for NLL. Intervals are pointwise and exploratory.

## Authorized worker and readback

The command below is a launch interface for a separately authorized eight-H100 node. Use an immutable observer release containing the exact model and training sources. The output directory must be new.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
torchrun --standalone --nproc_per_node=8 --module seed_dev \
  --data "$DATA" --checkpoint "$RUN/step-000512.pt" --sha256 "$CHECKPOINT_SHA256" \
  --report "$REPORT" --report-sha256 "$REPORT_SHA256" \
  --dev-sha256 "$DEV_512_SHA256" --out "$NEW_PRIVATE_OUT"
```

Retain the emitted `complete_sha256` independently. The only outputs are `aggregate.json` and `complete.json`. The latter binds the aggregate byte digest, checkpoint, development and report pins, training identity and observer source digest. On CPU with the same code, verify the files against the retained digest.

```sh
python -m seed_dev.verify --out "$NEW_PRIVATE_OUT" \
  --complete-sha256 "$COMPLETE_SHA256" --sha256 "$CHECKPOINT_SHA256" \
  --report-sha256 "$REPORT_SHA256" --dev-sha256 "$DEV_512_SHA256"
```

The verifier checks integrity and identities. It cannot establish custody or reconstruct unretained rows. Independent numerical replication requires a separately authorized rerun with the original inputs. Keep the reports and all source documents private.

## CPU regression checks

The tests use generated data, tiny weights, meta-device shapes and mocked process boundaries. They never read an actual development example or checkpoint.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider \
  experiments/icml2027/seed_dev/tests \
  experiments/icml2027/evaluation/tests/test_linked.py \
  experiments/icml2027/evaluation/tests/test_lexical.py \
  experiments/icml2027/ops/tests/test_latent_device.py
```
