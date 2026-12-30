# Check the decomposition of the 16K language cost

This independent verifier reads public aggregate scores and the [paired 4K and 16K parent](../../../results/icml2027/screens/shared-text.json). It checks the [frozen study](../read_horizon/DESIGN.md), all five mean losses for each domain and the whole panel, the paired arithmetic, the accounting for distant pages and the conditional denominators. It verifies the directions and support of the intervals. Only the private worker can recompute the paired bootstrap from the individual documents.

From `experiments/icml2027`, after completing two [private reviews](../read_horizon/README.md), set `A` and `B` to their absolute paths and `DIGEST` to the recorded SHA-256. The first command writes only a canonical aggregate after both reviews match byte for byte. The last command verifies the public copy.

```bash
set -eu
python -B -S -m horizon_results.review --sha256 "$DIGEST" --pair "$A" "$B" > "$OUT"
python -B -S -m unittest discover -s horizon_results/tests -v
python -B -S -m horizon_results.review --sha256 "$DIGEST"
```

The primary label applies to restricting the additive state with all historical lexical pages still eligible. A positive lower bound favors using just the recent additive writes for this read. A negative upper bound favors the full state. An interval spanning zero is unresolved. None of these labels authorizes a horizon change.
