# Reading through a 270,336-token interruption

Does a small posterior over page-specific predictors preserve useful
earlier evidence after many unrelated pages? We study that question
with 240 existing ordinary development windows and a frozen 4K neural
forecast. See the [fixed design](DESIGN.md) for the distinction between
the constructed memory span and the model's neural context.

The [reader](mix.py) combines 24 normalized sparse forecasts before
observing each accepted token. The [likelihood check](product.py)
reconstructs every prefix cost from products without calling the router.
The [opening index](index.py) uses ranks and sorted postings. The
[experiment](observe.py) compares every opening lookup with a direct scan
and checks page permutation symmetry at every position.

## Reproduction

From `experiments/icml2027` with Python 3.11+, NumPy 1.26.4 and the
historical development environment, run the generated tests.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
python -B -m pytest --import-mode=importlib -p no:cacheprovider -q interrupted/tests
```

To reproduce the development calculation in the authorized environment,
supply the existing ordinary-term and endpoint receipts, locked source
snapshot, old development views and tokenizer files as in
[calibrated_cache](../calibrated_cache/README.md). The complete earlier
aggregate must reproduce first. The CLI writes aggregate JSON to standard
output. It has no option for a different split or a GPU job.

```sh
python -B -c 'from historical_reader import launch
import sys
launch(["-m", "interrupted.run", *sys.argv[1:]])' ordinary \
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" \
  --private "$TERMS" --receipt "$RECEIPT" --shared "$SHARED" \
  --primary "$PRIMARY" --base "$BASE" > /path/to/first.json
```

Repeat in a fresh process with a different output path and compare the bytes.
Use the same release and the original source manifest. Do not mix snapshots.
The renderer takes only an anonymous, validated aggregate.

```sh
python -B - /path/to/first.json <<'PY'
import json
import sys
from pathlib import Path
from interrupted import report, wire
from interrupted.verify import validate
data = Path(sys.argv[1]).read_bytes()
result = validate(json.loads(data))
assert wire(result) == data
print(report.render(result["comparison"]), end="")
PY
```

No private tokens, example identities, checkpoints or case-level
predictions are included. The assignment algorithm uses public integer
positions in a private roster. It requires no model scores.
