# Verify one shared pair on the frozen S17 checkpoint

[Generation results](../../../results/icml2027/screens/SHARED.md) · [Scoring design](../shared_dev/DESIGN.md) · [Paired aggregate](../../../results/icml2027/screens/shared-generation.json) · [Gate](../../../results/icml2027/screens/copy-calibration-generation.json) · [Joint counts](../../../results/icml2027/screens/shared-transitions.json)

The 512 linked answers, 40 single-key cases and their repeated conditions were scored only on the development split. Two fresh replays of the recorded scores produced identical paired and calibrated aggregates. This does not reproduce model inference from scratch. The registered evaluator independently matched all 752 native scores to the earlier CPU run.

## Public checks

Use the repository root. The [reader](public.py) requires the exact aggregate bytes, source and completion identities, fixed training-only gate, original four cell and six contrast definitions, numerical tolerance, shared page budget, within-route changes, document and task totals, calibrated outcomes and transition counts. It does not access cases. The checks use the standard library only.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -S -m shared_results.public
python -S -m unittest shared_results.tests.test_generation
```

Each five-digit key in the transition counts encodes only binary answer correctness. From left to right, it records lexical S17, lexical S17 plus IDs, protected S17, protected S17 plus IDs and the earlier separate-search mixture. Thus `11011` in the span group counts cases recovered by both ID readers where protected S17 alone failed and lexical S17 succeeded. The counts contain no page IDs, raw answers or case order.

## Independent replay

First reproduce [both CPU generation packets](../shared_dev/README.md), then [the original comparison](../chain_dev/README.md) and the [training-fitted gate review](../copy_calibration/README.md) under their original source and hash checks. The [second calculation](recheck.py) reads only the three existing owner-held generation packets with their exact external seals. It requires NumPy. No worker, model or threshold search is involved. The output is a new private aggregate, subject to review before publication. Use a clean output directory outside the repository and inputs.

```bash
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m shared_results.recheck --lexical "$LEXICAL_PACKET" \
    --protected "$PROTECTED_PACKET" --original "$SEPARATE_PACKET" \
    --out "$PRIVATE_NEW/joint.json"
cmp "$PRIVATE_NEW/joint.json" results/icml2027/screens/shared-transitions.json
```

The second calculation directly resamples documents by index. It reproduces 10,000 paired draws using seed 20261229. The earlier calculation used counts of document multiplicities. Eight linked panels and six repeated key conditions each have three outcomes. Three more panels report net recovery. Per outcome we compare four cells, six contrasts and one historical contrast, yielding 495 estimates and their percentile intervals. Task, domain and first-question subsets retain the corresponding draws from the full panel. NLL uses token totals within every draw. This verifies arithmetic on the same cases and scores. It adds no independent seed or generalization test.

## Ordinary text

[Development decision](../../../results/icml2027/screens/SHARED.md#ordinary-text) · [Measurement protocol](../shared_dev/README.md)

Run the public checks from the repository root. No model or private examples are required. The final command additionally requires the three authorized, completed development packets.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -S -m shared_results.text_release
python -m pytest -q --import-mode=importlib -p no:cacheprovider experiments/icml2027/shared_results/tests
python -m shared_results.text_recheck --native "$TEXT_NATIVE" \
    --protected "$TEXT_PROTECTED" --earlier "$SEPARATE_TEXT"
```

[The public verifier](text_release.py) checks the two route receipts, pairing with the earlier lexical measurement, signed contrasts, changes by domain, locked calibration, support and activation accounting. [The private calculation](text_recheck.py) resamples whole documents directly. Each of two lengths has seven four-cell panels with six contrasts each. The length difference adds another panel. The two ID additions and the earlier-reader comparison contribute two sets of five and one length difference apiece. This gives 150 + 33 = 183 estimates with paired intervals. The observed zero affine activations leave no ambiguity in its losses.
