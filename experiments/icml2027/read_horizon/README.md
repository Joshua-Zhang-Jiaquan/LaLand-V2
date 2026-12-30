# How much distant history belongs in each read?

[Design](DESIGN.md) · [Earlier CPU comparison](../../../results/icml2027/screens/SHARED.md) · [Source checkpoint](../../../results/icml2027/screens/s17-lexical-s42.json)

The frozen lexical model uses a summary of nonselected memory alongside an exact latest page and two historical pages. Restricting the summary can keep distant pages available for exact retrieval. Here all arms see the original 16K encoding and predict the same suffix. The study cannot establish whether training with a shorter window would work, and it does not measure the speed of a new attention kernel.

## Checks before pooling

1. [Reconstruct the recent state](state.py) by replaying the original additive writes directly from the archived keys and values, starting at page 768. Use FP32 even under BF16 autocast. Ignore promotions from outside that span when subtracting, retain them as legal exact reads, and match background counts. Direct mass must be nonnegative. After subtraction, allow roundoff up to 2e−6 plus 32 FP32 epsilons times the original coordinate magnitude. Check the mass sum against the analytical count with absolute and relative tolerance 2e−5.
2. [Rebuild the lexical searches](scoring.py) from visible prefixes at each of the eight query boundaries. Translate short page numbers once. Keep the same archived representation and trained copy head. Check exact K/V, pointer IDs, the archive digest before and after reading, shared query plans and identical token losses wherever both lexical pairs agree.
3. [Verify the parent packet](worker.py) against the existing native release. Require both per-document full-suffix and final 28 slots per block to reproduce the FF native loss sums to 1e−7 nats. Preserve the original 4K score separately as S.
4. [Resample documents](analysis.py) within four domains and verify the primary endpoint and decomposition in two ways. Use the same draws for all cells, the conditional subsets and the four domains. Positive contrast wins count documents with strictly higher loss for the first cell of a subtraction. A positive FF minus RF favors RF. Conditional estimates weight by qualifying blocks and show valid draws when an empty subset occurs.

## CPU replay

The existing, pinned S17 checkpoint with its sidecar, development root and original native text packet are required. Use an owner-only output directory outside all inputs and the checkout. Run at the repository root. These commands work on an offline CPU host.

```bash
set -eu
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/read_horizon/tests
pin=139e73720e91185de04a0d8e7662d6ef20f5f396a428ccbabb0d2e09a0e148e0
test "$(python -m read_horizon.worker identity)" = "$pin"
args=(--expected "$pin" --data "$DATA" --out "$PRIVATE/horizon" --parent "$NATIVE_TEXT")
python -m read_horizon.worker preflight "${args[@]}" --checkpoint "$CHECKPOINT"
python -m read_horizon.worker run "${args[@]}" --checkpoint "$CHECKPOINT"
```

Verify the last logged digest against `complete.json`. Supply it as `RECEIPT` for two separate reviews. If an interruption requires resuming an unfinished packet, verify the last logged unit digest against `progress.json` and add `--resume` with that digest to the run command. No aggregate is available until all 128 units are sealed.

```bash
for copy in a b
do
  python -m read_horizon.worker review "${args[@]}" --complete "$RECEIPT" \
    --aggregate "$PRIVATE/horizon-$copy.json"
done
cmp "$PRIVATE/horizon-a.json" "$PRIVATE/horizon-b.json"
```

Keep the unit records private. The 32 CPU tests and preflight across 128 authenticated native batches passed before launch. Production training, the original long-context launcher and all confirmation and test material are outside this study.
