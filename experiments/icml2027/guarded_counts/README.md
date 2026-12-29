# Preserve the reader's choice during a frequency adjustment

[Registered training protocol](DESIGN.md) · [Decision rule](score.py) · [Packet checks](packets.py) · [Independent scorer](recheck.py)

The [unrestricted adjustment](../prefix_counts/README.md) lost seven related-key answers. This follow-up measures whether the loss improvement survives a constraint on each of the four proposed copy IDs. Retain a frequency change only in slots where the original proposal, including abstention, remains intact. Also force a shuffled assignment through the same operation. Both counts and shuffle use the same exponent of −1.

## Reproduce the two runs

Use the approved training root, the original protected selector and the two separately sealed [signature lookup fits](../signature_gate/README.md). Run from the repository root with a new owner-only output directory outside the checkout. The program opens only registered training packets. It verifies the earlier selector and calibration before scoring. The score files contain aggregate values and commitments.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
SOURCE=8f001d2809a2d420444ba1c84b79b008e32b8d24a3a0c9a45d8a86be5e981c34
test "$(python -m guarded_counts.worker --identity)" = "$SOURCE"
for run in a b
do
  python -m guarded_counts.worker --expected "$SOURCE" --data "$DATA" \
    --selector "$SELECTOR" --gate-a "$GATE_A" --gate-b "$GATE_B" \
    --out "$PRIVATE/score-$run.json" || exit 1
done
cmp "$PRIVATE/score-a.json" "$PRIVATE/score-b.json"
python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/guarded_counts/tests
```

Identical standalone copy choices and lookup decisions are required by the rule. The method can still affect the top token of a combined neural distribution. The experiment cannot establish a language-model improvement.
