# Where did the interrupted reader gain?

[Analysis plan](DESIGN.md) · [Closed experiment](../interrupted/TABLES.md)

This is an explanation of existing predictions. The repeated-span
labels use subsequent tokens. The code keeps them out of the reader
and checks the entire original report before constructing them.
This study cannot qualify a follow-up, rerank a model or reopen the
conditional one-page comparison.

## Reproduction

Use the [parent environment](../interrupted/README.md#reproduction)
from `experiments/icml2027`. Public tests require no language data.

```sh
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  interruption_repeats/tests interrupted/tests
```

The private replay uses exactly the ordinary inputs of the parent.

```sh
python -B -c 'from historical_reader import launch
import sys
launch(["-m", "interruption_repeats.run", *sys.argv[1:]])' \
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" \
  --private "$TERMS" --receipt "$RECEIPT" --shared "$SHARED" \
  --primary "$PRIMARY" --base "$BASE" > /path/to/first.json
```

Repeat with another output path. Compare both files byte for byte,
check `interruption_repeats.validate` and render the summary with
`interruption_repeats.report.render`. The report has no examples,
participant identifiers, prompt text or per-token predictions.
