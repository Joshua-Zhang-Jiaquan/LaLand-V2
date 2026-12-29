# Source overlap review

Use this independent CPU check to review the source boundary between development, the [registered comparison](../confirmation/README.md) and benchmark panels. It reads opaque metadata after an independent commitment check. It has no data path, model loader, scoring command or permission to unlock a split. The tests use synthetic metadata only.

An exact match can occur between a training example and a language suffix, or between one component of a long stream and a development document, even if every assembled stream has a different digest. A sorted family commitment also loses fragment order. This review checks both levels.

## Custody and use

1. Before case access, independently record the public paired proposal and the source-review intent. Use `confirmation.contract.intent_id` for the original comparison and `evaluation.long_context.digest` for the intent. Set `analysis` from `protocol.analysis_id()`. Commit the public registry digest, approved exclusion audit, normalization and family policies, custodian, sample counts by language domain and the descriptors of the exclusion inventories. Preserve the authenticated selection report for the 200M pair or the reviewed confirmation decision for the 1B pair. Call `protocol.verify_intent(intent, published=published, upstream=public, registered=registered, handoff=handoff)` with all four private comparison keys omitted from `public`.
2. Once independently authorized, a separate reviewer commits the sealed comparison, exact eligible universe, deterministic allocation and materialization receipts before scoring. Call `protocol.preflight` with the same arguments as `review` below, omitting `reader`. It checks the public registry and nominations, the private comparison lock, the source release and externally recorded digests. Capture the date, custodian and reviewer credentials, signed scope reports and approval sequence outside the input. Keep all commitments separate from untrusted input.
3. The custodian supplies a trusted lazy context manager `reader(section_name)` yielding canonical JSON object lines as bytes. No reader call occurs before preflight. Use `protocol.encode(row)` for a single line and `protocol.section(rows, attestation=report_sha256, complete=True)` for a descriptor. Input must use only the specified fields, a trailing newline and at most 4,096 bytes per line. Supply inert JSON structures. Reject duplicate keys when parsing the external proposal, handoff, release and lock.
4. Keep the resulting report under review. Separately authenticate the actual worker source mappings, signed benchmark exports, case coverage, materialization and the [paired evidence](../confirmation/README.md). A matching digest verifies integrity relative to a previous commitment. It cannot establish that the commitment came first, that the reviewer was independent, or that an inventory includes every example.

```python
from source_audit.review import review

report = review(
    intent, published=published, registered=registered, handoff=handoff,
    lock=comparison_lock, expected=lock_digest,
    release=source_release, sealed=release_digest, reader=reader,
)
```

[The synthetic builder](tests/test_source.py) specifies the complete packet. Each ID and each digest is a lowercase 64-character hex string. The public `ledger` is the SHA-256 of the metadata-only [benchmark registry](../benchmarks/registry.json). The `audit` must match the original comparison. The private release binds the intent and comparison digests, `evaluation.capacity.allocation` digest, section descriptors and independent reviewer. The signed audit should cover all training variants, previous experiments and development access, the crosswalk for each benchmark split and final export, and the candidate universe before sampling. For transfer, record any earlier confirmation exposures used for tuning under development. Matched use of the same registered panel at a different model size alone gives no independent sample of new documents.

## Evidence

Use one canonical identity scheme across sources. A `source` in a parent row identifies the immutable parent across shard boundaries, slices and file renames. Use the same tokenization and normalization for every exposure. For `exact`, `window`, `suffix`, assembled token digests and stacked prompt digests, use SHA-256 of contiguous little-endian unsigned 32-bit token IDs in row-major order, matching `evaluation.development._digest`. `family` identifies an independently adjudicated duplicate cluster. `reviewed` records whether this mapping was checked. Only exclusion rows with `reviewed=false` may have null `family` or `exact`. A numeric similarity score alone cannot certify a shared family. Retain the scoring thresholds, corpus coverage and review results outside this packet.

| Section | Witness and checks |
|---|---|
| `development` and each `benchmark_<suite>` | One parent row per distinct source. Collapse repeat presentations of the same parent within a suite across caps, models, generation passes and scoring tracks. Check all 20 named scopes in the registry, including cross-suite aliases. Their source crosswalks require external review against the actual export receipts. |
| `pilot_training`, `training`, `teacher` | Same parent fields. Read as streams after the smaller cohorts. Compare to development, benchmarks, language, candidate pool and assembled streams. Repeated fitting exposures are allowed. For an unused teacher, supply an independently attested complete zero-count descriptor and an empty stream. |
| `pool` | Parent fields plus `domain` and original `length` in tokens. Use English and Chinese metadata for documents 1,024 through 1,048,576 tokens. Reproduce the registered allocation across five lengths. Count available natural documents by minimum span, then assign longest first without reuse. Keep constructed streams separate. Unused eligible parents remain visible in the audit. |
| `language` | Parent fields plus `domain`, `length`, zero-based `start`, `window` digest of the 16K span, `suffix` digest of its final 256 tokens and positive suffix `bytes`. Reproduce the four-domain language commitment and compare parent, window and suffix hashes against other exposures. |
| `streams` | One row in allocation order with `domain`, `span`, `ordered_parts=digest(stream["parts"])`, `source` digest of the assembled tokens, `independent_source` digest from a separate reconstruction and `prompt` digest of the five intervention prompts. The ordered list binds source, family, length and take for each constituent. Rebuild the family manifest and deterministic placements, then reconcile the prompt commitment. A missing reconstruction has a null independent digest. |
| `views` | One independently attested assignment per basis, seed and role. See `protocol.views(lock)` for the expected form. Reuse each language suffix under both 4K and 16K context and each source under all five memory interventions. Require the same commitments for both arms at matched GPU-hours and positions. The 12 confirmation assignments or four transfer assignments never increase the independent document count. |

An absent descriptor is null. A supplied descriptor with no attestation has a null `attestation`. An incomplete but identified scope uses `complete=false`. These cases remain visible even when another section already has a confirmed overlap. A valid attested panel requires one consistent identity policy and reviewer coverage across all scopes.

## Interpretation

- `confirmed_overlap` records equality of a parent ID, an exact content hash or a family independently certified on both sides. Counts describe matching tags, so one parent may appear under several tags. Inspect the named scopes. A collision in unused candidates can invalidate the claimed eligibility audit without establishing contamination of scored examples.
- `missing_validation_evidence` covers absent inventories, attestations, sample strata, independent reconstruction, allocation or matched assignments.
- `unverifiable_overlap` covers incomplete provenance, unreviewed rows and suspected family links. Unresolved matches and all affected scopes are retained alongside the primary status.
- `no_overlap_detected_in_attested_metadata` applies only to the supplied metadata. This check cannot search arbitrary substrings inside longer documents, reproduce semantic deduplication, verify a teacher's or external reference model's pretraining data, authenticate reviewers or prove that scored cases came from the reviewed bytes.

A changed digest, malformed record, substituted assignment or inconsistent reconstruction stops replay with a generic error. The report returns counts and fixed scope names only. It always requires review. No status permits access, qualification or promotion. Constructed coverage reports 200 documents per language and length, 20 per depth bin and the separate 100 per language whose primary evidence lies strictly beyond 262,144 positions. These are design counts. They give no model accuracy estimate.

## CPU tests

From the repository root in the integrated checkout, run

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python -m pytest -q -p no:cacheprovider experiments/icml2027/source_audit/tests
```
