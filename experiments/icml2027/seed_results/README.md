# Audit the S24 seed diagnostic

This checks a [fixed S24 checkpoint](../../../results/icml2027/screens/s24-latent-persistent-s42.json) on the [existing paired diagnostic](../seed_dev/README.md). It changes the randomness used to construct latent history at inference. There is one training seed. It neither adds a training replica nor changes a nomination score.

The worker's completion digest binds the observer, model, development inputs and aggregate. The [exporter](export.py) requires a terminal success, a matching printed digest, billed GPU time and complete board telemetry. The [independent aggregate check](check.py) verifies the historical endpoint, route invariants, weighted language and task scores, units, direction and feasible bootstrap bounds. It checks the 672 paired routes and 13,636,608 committed positions. Individual draws and predictions are private to the original worker and cannot be reconstructed from these aggregates.

## Usage

Use a single CPU thread and the [project Python paths](../dispatch_guard/README.md). Keep the printed completion digest independently. Use two different new output paths. No worker starts from this module.

```sh
python -B -m seed_results.export --private "$PRIVATE" --complete "$STAMP" --out "$NEW_A"
python -B -m seed_results.export --private "$PRIVATE" --complete "$STAMP" --out "$NEW_B"
cmp "$NEW_A" "$NEW_B"
python -B -S -m seed_results.export --complete "$STAMP" --verify "$NEW_A"
```

The last command uses only Python's standard library, a public aggregate and the pinned S24 endpoint. It verifies the worker's content commitment and checks the reported billing fields for consistency. Independent scheduler billing requires the original private receipts. Reading the same outputs twice checks deterministic publication only.

## Verification before GPU results

The observer ID from the frozen allocation release and the integration checkout matched. Twenty CPU checks passed across the producer and audit modules. Reproduce the eight aggregate tests alone from `experiments/icml2027`.

```sh
python -B -S -m unittest discover -s seed_results/tests -q
```

## Published evaluation

See the [development results](../../../results/icml2027/screens/STATE.md#does-aligning-the-sampling-seed-help-the-persistent-latent-model). Verify the [aggregate](../../../results/icml2027/screens/s24-seed.json) against the completion digest recorded at worker exit. Run from the repository root with the project Python paths.

```sh
python -B -S -m seed_results.export \
  --complete 00f3f66124711e27c81363b2ee0a8b27a38b965e5d1bf3627fc87d36be9a91cb \
  --verify results/icml2027/screens/s24-seed.json
```

The two private exports and the public readback agreed. File SHA-256 was `f76d4b9e6d550a8c4c46b7e3f1a510dd832f26bb59095ccb16a12a551fc0378b`.
