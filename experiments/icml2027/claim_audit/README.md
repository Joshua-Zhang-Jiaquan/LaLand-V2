# Independent replay of distance and serving measurements

This optional offline audit covers the two controlled memory comparisons and the preregistered serving grid. It runs **after** an independently authorized evaluation. It has no model loader, corpus reader, launcher, disclosure grant or promotion decision. The separate 524K standalone test stays stopped.

## Feasibility audit

| Question | Finding from the public implementation |
| --- | --- |
| Can the external suites run from the repository alone? | The [20-suite ledger](../benchmarks/README.md) contains revisions and scorer entry points. Counts, templates and exports are unset. The [adapter](../benchmark_adapters/protocol.py) requires a separately trusted locked registry, blinded streams, tokenizer receipts, scorer environment and exclusion audit. Scorer dependencies, isolated code execution if applicable and a reference snapshot need separate verification. |
| Can a long benchmark establish recovery beyond 262,144? | The [paired benchmark reader](../benchmark_review/README.md) checks five suites with task, language, model, seed, batch and document pairing. A native prompt cap bounds input length. The evidence gap stays unknown. Use those curves only for the registered task populations. |
| Are 200 natural examples available per language and length? | [Historical upper bounds](../evaluation/LONG_CONTEXT.md) at 262,144 are 23 English and 5 Chinese documents. At 524,288 they are 2 and 1. Both bounds precede remaining overlap and content checks. Report actual natural counts separately. |
| Can assembled streams support the controlled design? | The historical short-document volume looks sufficient before exclusion. A custodian still has to resolve screen shards and check family, exact and near-duplicate overlap against train, development, language, benchmark and other panels. Only independently cleared streams qualify. |
| Can existing metrics alone be regraded? | The [serving writer](../evaluation/serving.py) saves an output digest and a reported correct count. The [controlled memory writer](../evaluation/long_context.py) saves scores and prompt identities. A complete audit also needs authenticated blind outputs and separately frozen targets. Mark unavailable historical witnesses as missing. Never infer a prediction from an outcome bit. |

The original [confirmation reader](../confirmation/README.md) remains authoritative for the complete packet, training histories and registered endpoints. This audit verifies additional witnesses. It cannot certify the identities behind a signed record, exhaustion of data exclusions, or a machine's actual execution environment. Synthetic tests support software checks only.

## Custody

Before registering an experiment, choose independent custodial, measurement and review roles. Keep the authenticated operator, custodian and reviewer identifiers private and distinct. Retain independent signed append-only records and an external trusted UTC timestamp for each step, including the program environment and release authorization. Verify all signatures, identities, clocks and permissions outside this library. The library verifies a strict order of canonical whole-second UTC values and the integrity of the supplied digests. It has no trusted time or signing service. A packet and a set of freshly calculated digests from the same sender cannot establish provenance.

1. **Before case construction**, freeze the original public confirmation intent and nomination or transfer approval. Pin a separate serving workload in advance using disjoint, already authorized inputs. The full-width prefill should use independent filler over its final 256 positions. Serving generation consumes only the prefix. Keep answers in separate custody. The original serving-grid digest is part of the public intent, so deriving that workload from future controlled cases would be circular.
2. Register the audit intent against the same public handoff with `protocol.verify_intent`. Independently retain the intent digest as `published`. Its name refers to the registered digest. Keep the full sidecar, including any answer hashes, private. A digest alone does not conceal a short answer.
3. **After registration**, the authorized custodian seals the original comparison lock and independent targets. Register the lock digest `expected` and the sidecar digest `sealed` before any model can touch a request. The custodian should independently derive each far witness from the exact five ordered conditions in `long_context.construct` and attest the source, prompt, placement and answer binding. This reader never opens source text or model prompts.
4. Record the start of the authorized measurement window. Use the registered live routes and immutable checkpoints. Capture blind outputs in restricted storage. Freeze these records before grading. Each repeated timed and instrumented serving pass must agree on all generated IDs. A separate untimed output replay must match the timed digest exactly. For far rows, retain outputs directly with authenticated checkpoint and prompt provenance. Their original score rows contain no prediction digest. An independent authorized reproduction must be labeled separately.
5. After blind collection ends, an independent reviewer verifies the restricted output archive and original evidence packet. Check costs, documented interruptions and the complete set of attempted cases. Record the evidence commitment, output commitment, measurement start and end, and review time in the receipt. Independently pin its digest as `audited`. Supply all five external pins to the offline reader only under an approved private replay policy.

Never allow an input packet to name a callback or choose its own pins. Enforce role separation and storage access controls even after the chronology check. Preserve archives only under the applicable retention policy. Inspect aggregate output for disclosure risk before any release.

## API and schema

The [synthetic fixture](tests/synthetic.py) builds both the three-pair 200M and single-pair 1B schemas with invented metadata. All object commitments use `evaluation.long_context.digest`, except the existing serving tensor identities, which hash contiguous little-endian signed 64-bit token IDs.

```python
from claim_audit.protocol import verify_intent
from claim_audit.review import review

# Registration uses case-free metadata only.
verify_intent(intent, published=published, upstream=public_intent,
              registered=registered, handoff=handoff)

# Separately approved offline review after collection.
aggregate = review(
    intent, published=published, registered=registered, handoff=handoff,
    lock=lock, expected=expected, seal=seal, sealed=sealed,
    receipt=receipt, audited=audited, reader=open_private_section,
)
```

The metadata consists of plain JSON values from independent records.

- `registered` is the digest of the original public intent. `handoff` is the selected development receipt or approved previous confirmation decision. The complete `lock` includes the original private commitments.
- `intent` carries `version` from `protocol.VERSION`, `analysis` from `protocol.analysis_id()`, `registered`, `declared_at`, `fixture`, `operator`, `hardware` as the serving hardware dictionary digest, `efficient` as the predeclared model descriptor and `workloads`. Workloads are keyed by decimal training seed. Each list covers ascending span and then batches 1 and 8, with fields `span, batch, full, target, width, seed, warmups, repeats`. Here `seed` is the generation seed. The tensor commitments for input and answer IDs are `full` and `target`. The answer width is between 1 and 256.
- `seal` contains `published, lock, sealed_at, custodian, targets_sha256` with `lock=expected`. The receipt contains `sealed, evidence, outputs_sha256, started_at, completed_at, reviewed_at, reviewer`. Evidence is the original `confirmation.review.evidence_id`. Use timestamps like `2027-01-01T00:00:00Z`.
- The trusted reader receives one fixed section name at a time. It returns a context manager yielding private UTF-8 JSON bytes. The reader checks all metadata before requesting even the first section. The first section `packet` contains `comparisons, histories, timings, inventory, nominees, previous` for the original review. Use null for the unused handoff field. The two subsequent sections `predictions` and `targets` each have `far` and `serving` maps. Prediction commitments and structure are checked before opening targets. All case identifiers and outputs remain private.
- In `predictions.serving`, key by checkpoint digest and then by the original workload digest. A value has shape batch × 256. Key `targets.serving` by workload digest only. Each value has shape batch × answer width. The same answer prefix width applies to both models.
- In `predictions.far`, key by checkpoint digest and then by source digest. Store `prompt` as the matched digest, `first` as the initial argmax ID, and `generated` as five rows of four generated IDs for intact, removed, updated, unrelated-before and unrelated-after. Under `targets.far`, key by source only. Store the same `prompt` digest and the four-token arrays `answer, alternate, fixed`. The initial argmax is separate from the first generated ID. A checkpoint shared by both comparison bases has one output record.

## Interpretation

**Distant recovery.** Verify the full constructed 2,000-stream schedule and exact positions. Regrade all 100 gaps strictly greater than 262,144 in each language, twenty in each of the five farthest bins at 524,288. Report intact minus removed accuracy and the candidate-minus-control difference at equal positions and matched trainer hours. Keep overwrites, stale answers and conditional unrelated-key preservation separate. The original candidate recovery bound concerns its own net accuracy. A positive lower bound on that quantity alone does not establish superiority. Replay 10,000 shared seed and stratified document draws against the original intervals. The 1B pair has document uncertainty conditional on one seed. This check adds no significance tests. Routing, retention and first-token NLL remain separately authenticated measurements.

**Serving.** Use the full ten-cell grid for each pair on one isolated BF16 H100 per call. Recompute complete-request and generation-only GPU-seconds per token and per correct prefix. Repetitions time the same batch. With zero correct answers the corresponding cost is unavailable. TTFT ends at first user-visible block delivery. The 1.30× rule uses request cost. Report the log-median full-prefill slope against the 1.2 target separately. Include actual repeat counts when interpreting p95. Mixed-length benchmark timings and scheduler billing answer different questions.

Each cell’s serialized full-prefill and request times must fit the recorded measurement window within its one-second timestamp resolution. Calls on different workers can overlap. Warmups and independent meter replays are outside the timed sum, so this check gives only a lower bound on wall time. The separate meter replay covers logical counters and bytes. State storage includes overlapping components. Device allocator peaks, lifetime process RSS and application counters have different scopes. Power is optional board-level energy divided by request time. Missing energy stays unavailable. None of these measurements alone proves kernel utilization or device bandwidth.

## CPU verification

From a source checkout with the matching public dependencies installed, run the synthetic suite with no accelerator access.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m pytest -q -p no:cacheprovider experiments/icml2027/claim_audit/tests
```
