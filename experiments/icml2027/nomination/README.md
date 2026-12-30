# How the development shortlist is proposed

This procedure takes place before any 2,048-update continuation. The six objective comparisons have a different evaluation estimand. They remain in the 38-run inventory as historical non-finalists. The remaining 32 designs come from the fixed matrix and the verified S17 route decision. At the time this rule was written, results for eight of those 32 were known. This is a development decision informed by those results. It supplies no independent confirmation.

## Eligibility and ordering

Every matrix entry requires a complete authenticated seed-42 result or an explicit reviewed failure or hold. An exception records the run ID, full recipe digest, original release manifest SHA-256, status and external audit digest. No published result may be replaced by an exception. Verify provenance against the scheduler ledger separately. A digest by itself cannot attest why a run failed. No proposal can be built from an incomplete roster.

Use the [existing qualification](../finalist_dev/reports.py) for replay, synchronized training time, board memory and the mass audit. An ineligible profile still appears in the reports. The 512-update screen is an intermediate selection check. The full 16K stage gate applies at the later context boundary. For each of two classes, one state pass and repeated state updates, retain up to two eligible recipes.

1. Choose the lowest equal-domain causal NLL at update 512. Break ties by higher English-plus-Chinese net single-key count, lower linked causal NLL, higher synchronized training throughput and then lexicographic ID.
2. Among the remaining recipes of the same class, choose the greatest net single-key count. Break ties by lower causal NLL and then the remaining criteria in step 1.

Both classes must qualify. This is a tradeoff at equal training positions. The [final ranking](../finalist_dev/README.md) uses common-cost causal loss then net exact and request time. It requires fresh evidence from the continued models and a separate lock. The reader diagnostics, synthetic examples, oracle runs and sealed cases cannot nominate a model.

## Proposed timing rule

Use the actual 512-update exit hours plus any teacher preparation. Estimate ordinary costs from the median post-warmup clock increment away from known evaluation and save boundaries. Estimate intermediate validation from steps 256 and 384, save overhead from the steps following 128, 256 and 384, and final validation from 512. An unscheduled pause or time-alarm evaluation may be an outlier. Forecasts can be wrong.

Let C be the lowest projected cumulative price at step 2,048. Search thresholds from 0.72 C through 0.86 C, at least 0.10 H100-hours beyond every measured screen exit including teacher preparation. Consider the lower, center and upper threshold implied by each projected 128-step grid point, the search boundaries and all adjacent midpoints. Prefer more arms predicted to land naturally in [T, 1.02 T]. Among ties minimize maximum, then summed, absolute deviation from 1.01 T in units of T for those arms. Finally prefer a later T. If this range is empty, no proposal is available.

The criterion uses no continuation outcomes. A publication at exactly T counts. Keep **the first actual publication at or beyond T** including clean pauses and reject overshoot above 2%. Count actual validation and prior saves. Match by the recorded clock including preparation, never by these estimates. The scheduler bill stays separate. A missing first payload invalidates the comparison even if a later payload fits.

## Two reviews and live observation

Run from the published implementation with the project Python paths. The first command returns only a review preview. The second is allowed after the roster closes and the preview digest has been independently recorded. Both require unused private output paths. For documented failures, pass the identical `--exceptions FILE` on both commands. No utility here writes live pins, approval files, pause flags or scheduler requests.

```bash
python -m nomination.register --private "$PRIVATE" --data "$DATA" --out "$PREVIEW"
python -m nomination.register --private "$PRIVATE" --data "$DATA" --out "$PROPOSAL" \
  --reviewed "$REVIEWED_PREVIEW_DIGEST"
```

The second pass rechecks checkpoint bytes and original reports and reconstructs the full preview including both timing-log hashes. Inspect the proposed roster, actual launch ledger, teacher, publication forecasts, storage and source releases before committing the nested `shortlist` and its digest independently. The proposal and the operating approval are separate records. Verify each exact continuation spec against its screen and the signed-off list.

Preserve previous retention requests. `monitor.retention(None, previous)` proposes the union with the 512–2,048 grid. At a clean pause include its additional step via `monitor.retention(step, previous)` before restart. External retention only keeps already published files. The operator may request a clean pause for a worker approaching its clock target. Avoid launching further attempts before verifying the first eligible checkpoint. All continuations require the original frozen source and the same optimizer state.

```bash
python -m nomination.monitor --lock "$REVIEWED_SHORTLIST" --expected "$COMMITMENT" \
  --name "$RUN" --training "$TRAINING_JSONL"
```

This read-only observation uses the trailing ordinary update rate. It cannot account in advance for a score, restart or publication in progress. The post-exit [clock audit](../finalist_dev/clocks.py) remains mandatory.

## Reporting a linear-only reader

The [S16 adapter](linear.py) retains the frozen reporting and qualification policy for all other rows. The [native partition](../architecture/memory.py) returns the entire additive state before subtraction if sparse reads are disabled. S16 inherits the correction option, but no subtraction is executed or sampled. The original report and snapshot checks would reject a correct S16 worker record with that absent field.

Require the complete registered S16 architecture, exact recipe and eight ranks. Reject any S16 mass measurement, including an explicit null field. The adapter never substitutes zero. The [regression suite](tests/test_linear.py) checks source equivalence to both frozen validators outside the narrow changes and the added S16 checks. Apply this adapter at screen export, nomination, continuation intake and terminal handoff. Original trainer sources and all 98 pinned Phase D dependencies remain unchanged.

```sh
python -B -m nomination.linear --pilot "$PILOT" --private "$PRIVATE" --run "$ID" --out "$NEW_REPORT"
```

The [S38 hybrid control](../controls/sparse.py) does use subtraction. The frozen [trainer](../training/train.py) records the sampled mass audit only for research models. Its absence in S38 leaves the numerical check unmeasured. Do not interpret that blank as zero flagged coordinates. The [region bound](../region_bound/README.md) is another limitation specific to S15, S16 and S20.
