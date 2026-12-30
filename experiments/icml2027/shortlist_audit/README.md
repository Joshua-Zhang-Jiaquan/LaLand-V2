# Public check of the 512-update development screen

This read-only tool reproduces the [nomination ordering](../nomination/register.py) and the [clock fit](../clock_fit/README.md) from public aggregates. It uses the Python standard library and the repository's standard-library timing readers. It reads no private cases, holdouts, model weights or scheduler records. The output always sets `scheduler_authenticated`, `selection_ready` and `matched_cost` to false. It cannot approve a continuation.

## Reproduce

Run in the checkout containing the reports under review. Pin the clock panel and timing fit by their independently reviewed file hashes. The following example uses the incomplete public inventory from `0cd9cf0` together with this verifier.

```bash
cd experiments/icml2027
Q=../../results/icml2027/qualification
python -B -S -m shortlist_audit \
  --clocks "$Q/clocks-dec30-30.json" \
  --sha256 ad255bd077748f07c8c23b626a37d68dd11d009c410b356fe4531ad0ff74eb97 \
  --fit "$Q/clock-fit-dec30-30.json" \
  --fit-sha256 53a7025ae152e56c255c5828bf38c8fff1923330ce2727452e85d101b7dd15e7
python -B -S -m unittest discover -s shortlist_audit/tests
```

The rehearsal contains 30 component reports and 24 compressed timing rows. S37 and S38 were pending. Its group leaders are provisional. The saved four-arm fit is checked and the full-register projection remains null.

For the completed public review, supply the final hashes in `CLOCK_SHA` and `FIT_SHA`. Set `SUMMARY` to a fresh output path. An independent verifier supplies `SUMMARY_SHA` after reviewing the published summary.

```bash
args=(--complete --clocks "$Q/clocks-dec30-38.json" --sha256 "$CLOCK_SHA"
      --fit "$Q/clock-fit-dec30-38.json" --fit-sha256 "$FIT_SHA")
python -B -S -m shortlist_audit "${args[@]}" > "$SUMMARY"
python -B -S -m shortlist_audit "${args[@]}" --verify "$SUMMARY" --expected "$SUMMARY_SHA"
```

The CLI emits sorted compact JSON with one final newline. Verification requires identical bytes and the supplied digest. Exit 0 means reproduction succeeded under the requested checks. With `--complete`, exit 1 means a full projected window with external fit verification is unavailable. Exit 2 indicates invalid input or a failed reconciliation. Partial reports are only useful for development review.

## Evidence and interpretation

* The six objective screens have a different estimand and never enter the ranking. Their report hashes and those of S07 through S36 are committed by two digests of the canonical identifier-to-file-hash maps in [records.py](records.py). The objective decision, S17 anchor, submitted specifications, checkpoint uniqueness, trainer identities and original releases are checked. For S37 and S38 the frozen control recipes are reconstructed independently. A full audit requires file hashes for every component in the pinned clock panel. Hashes bind reviewed bytes. The private review must still verify the scheduler provenance, actual checkpoints and raw clocks.
* A component covers seed 42, step 512 and 268,435,456 positions. The qualification reproduces the eight replay checks, steps 21 through 120, peak board fraction strictly below 0.968 and the registered subtraction audit. S16 has no subtraction field. `rate` is measured global training positions per second. Scheduled and trainer exit hours are separate reported H100-hours. Teacher preparation enters the two latent arms' timing estimates once each. It adds no duplicate scheduler charge.
* `language_order` sorts the eligible looped and single-pass arms separately by rising equal-domain causal NLL, falling English plus Chinese net single-key recoveries, rising linked causal NLL, falling throughput and then identifier. Each `development_picks` list starts with the language leader, followed by the best net recovery among remaining eligible arms using the same tie breakers. These descriptive lists never grant finalist status.
* Each compressed timing row must agree with the report hash, checkpoint, decoder, training exit, teacher and component constraints. The tool checks both log hash fields and recomputes per-decoder medians. It cannot recover the underlying clock increments from those hashes. When all 32 reports and timing rows exist, it reproduces the registered timing estimate and grid projections. Supplying the fit checks every field including the sensitivity scenarios. The actual first published crossing and the 2% bound still require the independent continuation audit.

## Closed 38-screen inventory

The [complete arithmetic review](../../../results/icml2027/qualification/shortlist-38.json) reproduces six objective checks, 32 component qualifications and both classes of [development picks](../../../results/icml2027/NEXT-ROUND.md). The [timing fit](../../../results/icml2027/qualification/clock-fit-dec30-38.json) predicts two regular grid crossings inside the common interval without restart cost. The actual crossing must be verified for each model.

From `experiments/icml2027` run the following against the committed files.

~~~sh
Q=../../results/icml2027/qualification
python -B -S -m shortlist_audit --complete \
  --clocks "$Q/clocks-dec30-38.json" --sha256 7a761c9ad364d156e17ad50a6ce9cae14424d76805cdbbe7371cef451973e889 \
  --fit "$Q/clock-fit-dec30-38.json" --fit-sha256 d8f23b76f5379612f1bc44c0e4d954791510848b557e77a242b49baa5aa07a72 \
  --verify "$Q/shortlist-38.json" --expected 71cc1f231d98094945d467541d7bb9d3cf5c4c1c8cb4babcbce93eb458c236c0
~~~
