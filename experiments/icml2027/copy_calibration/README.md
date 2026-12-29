# Teaching the S17 pointer when to abstain

The [design](DESIGN.md) fixes one binary decision for a 32-token block, using only the prefix. The neural reader always uses the protected pair. Accepting the proposal mixes an extra ID distribution into the first four slots. Rejecting it leaves the neural probabilities unchanged. Treat this as an exploratory CPU study. It cannot affect training, screen selection or the sealed evaluations.

## Freeze the decision

Use the repository checkout and Python environment from the [shared development replay](../shared_dev/README.md). Set `DATA` to the prepared pilot root, `SELECTOR` to the locked [training selector](../chain_transfer/README.md) and `OUT` to a new private directory outside the repository. Keep each fit, selector and development packet private. Publish only case-free summaries.

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SOURCE=1b52c42304d83c8f528bcd98432578a39b95dbadd017f9ca084ab4b2cff66cea
python -m copy_calibration.fit fit --data "$DATA" --selector "$SELECTOR" \
  --source "$SOURCE" --out "$OUT/fit-a.json"
python -m copy_calibration.fit fit --data "$DATA" --selector "$SELECTOR" \
  --source "$SOURCE" --out "$OUT/fit-b.json"
cmp "$OUT/fit-a.json" "$OUT/fit-b.json"
sha256sum "$OUT/fit-a.json" "$OUT/fit-b.json"
```

Both fits start from the same training bytes in separate processes. Record the first commitment before running the second fit. Stop on any difference. The source digest covers the protocol, software versions, selector, pointer, training manifests and the fitting code. Reproducing the same hashes checks deterministic execution in this environment. Both fits share the same observations and code.

Only after checking equality, set `MODEL_SHA` to the first commitment and run the fixed gate on a third training packet.

```bash
python -m copy_calibration.fit audit --data "$DATA" --selector "$SELECTOR" \
  --source "$SOURCE" --model "$OUT/fit-a.json" --sha256 "$MODEL_SHA" \
  --out "$OUT/training.json"
```

`correct` counts proposals that match every scored target ID. `accepted_correct` adds the four-slot eligibility check and the strict threshold. These address counts cannot establish generated accuracy or language loss. Count ordinary documents at the union of both lengths, and report activations independently at each length. The third-highest maximum restricts activation only on the calibration packet. There is no statistical guarantee about the rate on a new sample.

## Development comparison

For each completed `generation` and `text` family, run [the original shared replay](../shared_dev/README.md#review) first. Use the reviewed output digests for `PAIRED_SHA` and `TRAINING_SHA`. Supply the same private worker folders for that family. Use a new output file for each invocation.

```bash
python -m copy_calibration.review --data "$DATA" --selector "$SELECTOR" \
  --first "$OUT/fit-a.json" --repeat "$OUT/fit-b.json" \
  --training "$OUT/training.json" --training-sha256 "$TRAINING_SHA" \
  --paired "$PAIRED" --paired-sha256 "$PAIRED_SHA" \
  --native "$NATIVE" --protected "$PROTECTED" --out "$OUT/$FAMILY.json"
python -m pytest -q --import-mode=importlib experiments/icml2027/copy_calibration/tests
```

The reviewer checks both fit files against the training commitment, replays the protected and lexical routes and reproduces the original comparison. It independently reconstructs all 16 integer features, the threshold decision and the eligibility of all four slots. The 752 answer decisions include 512 linked queries on 32 documents and six conditions on each of 40 single-key trials. The text replay covers 256 plain documents with the same 256-token suffix at both 4K and 16K.

Read each effect as the calibrated outcome minus the named control. `protected` uses the same protected neural route with the extra ID distribution disabled. `always` enables the mixture throughout. `lexical` uses the original lexical neural route. The lexical contrast can include a change in both the route and the probability model. Positive accuracy and negative loss differences favor the calibrated model.

The aggregate text receipts cannot recover individual token losses. All-on and all-off documents have a known effect against the protected neural reader. On partially selected documents, [support bounds](../selector_stability/bounds.py) limit how much of the observed change could come from accepted blocks. Short-minus-full subtracts opposite endpoints inside each paired document. Report the mean lower and upper endpoints separately from their paired 95% bootstrap intervals. All intervals use 10,000 draws and preserve the original document strata. No generated-history rollout is implied.

## Independent check of the frozen threshold

[Training results and limitations](../../../results/icml2027/screens/CALIBRATION.md) include a sensitivity check for the final address reduction. The independent implementation counts n-gram starts, folds integer scores with Python sums and sorts the 3,072 document maxima. It reproduces the stored FP32 ID choices by retaining only the first lane per token. It also checks differences under FP64 accumulation. The same three committed packets are used throughout. No new decision threshold is fitted.

```bash
python -m copy_calibration.recheck --data "$DATA" --selector "$SELECTOR" \
  --first "$OUT/fit-a.json" --repeat "$OUT/fit-b.json" \
  --training "$OUT/training.json" --training-sha256 "$TRAINING_SHA" \
  --out "$OUT/training-reference.json"
```

## Explain the rejection

The [fixed ordering diagnostic](ORDERING.md) uses the same reviewed training and reference commitments. It exports counts of distinct ordinary documents and exact feature collisions. See [the rank comparison](../../../results/icml2027/screens/CALIBRATION.md#why-a-different-cutoff-cannot-rescue-this-score).

```bash
python -m copy_calibration.ordering --data "$DATA" --selector "$SELECTOR" \
  --first "$OUT/fit-a.json" --repeat "$OUT/fit-b.json" \
  --training "$OUT/training.json" --training-sha256 "$TRAINING_SHA" \
  --reference "$OUT/training-reference.json" --reference-sha256 "$REFERENCE_SHA" \
  --out "$OUT/training-ordering.json"
```
