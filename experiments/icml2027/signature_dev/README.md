# Reconstruct a frozen block decision on generated answers

[Design](DESIGN.md) · [Model-side parent](../../../results/icml2027/screens/SHARED.md) · [Training-only fits](../../../results/icml2027/screens/SIGNATURE.md) · [Independent calculation](independent.py)

The reader compares four outcomes on one S17 protected pair. They use the trained neural head alone, always add the ID branch, switch it on with the affine classifier or switch it on with the overlap lookup. Both switches use the fits from the same training and calibration packets. The earlier affine experiment on another training set remains a separate historical reference.

The decision is made before a query from the pair, query tokens and completeness of the four proposals. For a given clean prefix it applies to every reveal. We can therefore use the entire saved answer, first token and causal score from the chosen arm. This comparison cannot reconstruct an interaction with earlier model-generated blocks. Development cases, model, threshold and outcomes remain fixed.

## Verification and reproduction

Set `DATA` to the verified root of the training packets and development panel. Supply the selector and both independently sealed private [signature fits](../signature_gate/README.md), plus the two original complete [CPU run directories](../shared_dev/README.md) of the requested family in `NATIVE` and `PROTECTED`. Use the repository root and a fresh owner-only output directory outside the repository and inputs.

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
KIND=generation
PAIRED=c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c
SOURCE=5e2e1f85af52f5c0e141fae0e25e0d9ae9ea393873b6696660d2946bc9594e92
test "$(python -m signature_dev.worker "$KIND" --paired-sha256 "$PAIRED" --identity)" = "$SOURCE" || exit 1
for run in a b
do
  python -m signature_dev.worker "$KIND" --paired-sha256 "$PAIRED" --expected "$SOURCE" \
    --data "$DATA" --selector "$SELECTOR" --gate-a "$GATE_A" --gate-b "$GATE_B" \
    --native "$NATIVE" --protected "$PROTECTED" --out "$PRIVATE/$KIND-$run.json" || exit 1
done
cmp "$PRIVATE/$KIND-a.json" "$PRIVATE/$KIND-b.json"
python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/signature_dev/tests
```

Never upload keys, decisions, document identifiers, tokens, prompts, checkpoint files or private run directories. Both results are conditional on the previously examined development panel. No threshold, training recipe, GPU job or arm selection changes.
