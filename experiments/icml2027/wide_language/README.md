# How long training affects ordinary language loss

[Checkpoint comparisons](TABLES.md) · [Effect definitions](../wide_effect/README.md) · [Evidence checks](../wide_save/README.md)

At 7.043 billion input positions, the second flat read reduced 16K development NLL by **0.02021** nats per target relative to the single flat read (paired 95% interval 0.01328 to 0.02710). The difference in how much each reader gains from 4K to 16K was +0.00083 [−0.00117, +0.00270]. The first result favors F2 for this ordinary language panel. The second leaves the source of that advantage open. Context beyond 16K needs a separate test.

These checkpoints share seed 42 and the same data order. Step 11,002 ended the first 120 updates at width 131,072. Step 11,008 is six updates later. Comparing these observations does not isolate a training width effect. It includes the additional exposure, differences in optimizer state and the stage schedule. At each width we compare the two profiles with their immediate predecessor. Ordinary saves use the initial 120-update profile at their training width as the reference. The 256 documents and 256 targets per document are reused throughout development. CIs describe variation in this panel and have no sequential testing correction. No result on this page changes the training gate.

## Replay

Use the experiment directory and one CPU thread. The public command checks the entire receipt inventory against the published hashes, linked stage observations, signed domain and slot means and difference identities.

~~~sh
python -B -m wide_language.table | cmp - wide_language/TABLES.md
python -B -W error -m unittest discover -s wide_language/tests
~~~

The paired bootstrap additionally needs the private training snapshots and development reports. The reader verifies frozen document commitments, the run metadata and matching training positions and corpus commitments, then measures the differences within documents. Use `--group flat`, `--group hierarchy` or `--group all`. A partial cohort never includes the missing readers.

~~~sh
python -B -m wide_language.run --root "$ROUND_FOUR" --group flat --step 11002 \
  | cmp - wide_language/evidence/flat-11002.json
python -B -m wide_language.run --root "$ROUND_FOUR" --group flat --step 11008 \
  --prior wide_language/evidence/flat-11008.json \
  --pin 50ae5b4dc35dafb3b12830a6adaf82e9ddebebaa5d82918c7295f8a2a3bd10f9 \
  | cmp - wide_language/evidence/flat-11008.json
~~~

Ordinary checkpoints can rotate before another reader reaches the same step. On first observation, omit both `--prior` and `--pin` to require the complete binary. The checked eight-field observations can also be retained individually, with an independent hash for each. In that case `wide_language.join` accepts a repeated `--witness FILE SHA256` in F1, F2, H1, H2 order for the requested group. It recomputes the paired statistics using the full reports. A missing payload requires a trusted prior and emits a warning. This recovers earlier evidence without claiming a fresh binary check. The two profile anchors use [boundary receipts](../boundary_snapshot/README.md) from their original full payload checks.
