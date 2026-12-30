# Recheck the joint S17 decision

[Result](../../../results/icml2027/screens/JOINT.md) · [Private measurement procedure](../route_switch/README.md) · [Paired reconciliation](../route_switch/reconcile.py)

The public check needs only standard Python and the committed aggregate records. Run from the repository root.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -S -m route_results.report
python -S -m unittest discover experiments/icml2027/route_results/tests
```

The verifier checks both source identities and the original shared and lookup records before reproducing the decision. It covers all denominators and signed contrasts, paired wins, independent primary interval, bounds on lookup outcomes, observed context differences and the direct mixed-suffix comparison. Twelve additional public tests check the file boundary, absent or unexpected inputs, arithmetic and decisions. The hashes authenticate the selected bytes. They cannot establish that a worker executed independently.

The measurement owner can reproduce each public file from two independently generated copies. These commands require prior authorized measurements. Use a new filename in a private directory.

```sh
python -S -m route_results.report --export generation \
    --pair "$PRIVATE/answers-a.json" "$PRIVATE/answers-b.json" --output "$PRIVATE/publish-generation.json"
python -S -m route_results.report --export text \
    --pair "$PRIVATE/text-a.json" "$PRIVATE/text-b.json" --output "$PRIVATE/publish-text.json"
for family in generation text; do
    cmp "$PRIVATE/publish-$family.json" "results/icml2027/screens/joint-$family.json" || exit 1
done
```

The text export omits document-dependent postings, hits, duplicate counts and storage details from the one mixed observation. It keeps totals needed to verify the number of reads and the maximum deviations. The generation record reports retrospective selection on clean prefixes. Its empty execution field reserves direct generation checks for a separately verified record.

## Check each document in the direct run

Run the [ordinary generation review](../route_switch/README.md) twice. For a third check of the same sealed packet, keep the arguments and assign a separate output name.

```sh
python -m route_results.unit_check review generation "${g[@]}" --out "$PRIVATE/direct" \
    --complete "$COMPLETE_SHA" --aggregate "$PRIVATE/by-document.json"
cmp "$PRIVATE/checked-a.json" "$PRIVATE/by-document.json"
```

The added check reconstructs the selected answer margins separately for each of 32 linked documents and 40 six-view trials. A positive error on one document cannot cancel a negative error on another. It verifies both correctness flags independently, including the parity of flip counts, and rebuilds the work sums and loss discrepancy maxima. The reviewed bytes must be unchanged. All runs reuse the same measured queries. The saved first flag scores the initial first-slot prediction and the exact flag scores the short target after four reveals. They need not be nested. The packets cannot establish identity of incorrect strings or complete logits.

## Reproduce the published direct comparison

Run `python -S -m route_results.release` with `experiments/icml2027` on `PYTHONPATH`. The [release check](release.py) requires separately recorded digests of the completed packet, the full reviewed aggregate and the smaller public [direct evidence](../../../results/icml2027/screens/joint-direct.json). It restores the original parent fields and checks that the combination reproduces the full reviewed SHA-256. The execution decision is independent of the earlier development criterion. It accounts separately for the extra denoiser calls used to score known answer prefixes.

For the private reproduction, compare all three review files and their logged digests. Call `direct.export(path_a, path_b, release.COMPLETE)` with two absolute review paths and pass its result to `release.check`. The private review files and packets stay outside version control.
