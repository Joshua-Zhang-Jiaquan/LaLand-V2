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
