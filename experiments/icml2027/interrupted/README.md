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

## Result on a constructed 286,720-token memory

[Paired estimates](TABLES.md) · [Verified aggregate](result.json) · [Fixed decisions](DESIGN.md)

**The posterior improved the mean, but the distance criterion failed.**
The earlier openings were separated from the final prompt by 270,336
tokens. The assigned opening's closest successor was 274,177 positions
behind the first prediction. The neural model still saw just 4K tokens.

| Reader | Nats per target | Pairs where the posterior won out of 120 |
|---|---:|---:|
| Known opening and recent | 3.266404 | 41 |
| Posterior over 23 openings and recent | 3.268504 | — |
| Uniform page pool with adaptive recent weight | 3.293074 | 66 |
| Global latest-four lookup | 3.295072 | 116 |
| Recent only | 3.324193 | 88 |
| Remove assigned opening | 3.324770 | 97 |
| Exchange assigned opening | 3.324828 | 101 |

The pooled means are descriptive. The posterior retained 96.37% of
the improvement over recent from supplying the opening directly.
However, the prior alone bounds its excess over that specialist by
log(46)/256, or about 0.01496 nats per prediction. Staying close does
not imply that the reader identified the relevant page on every query.
The aligned page held strictly more weight than every other page on
28,251 of 61,440 pre-token decisions (45.98%). Mean weight was 0.3074
on that page and 0.4023 on recent.

### Why the criterion failed

In split 0, recent minus posterior was 0.047697 with a simultaneous
interval of [−0.016307, 0.111700]. Removing the assigned opening cost
0.048332 [−0.015669, 0.112332] and exchanging it cost 0.048389
[−0.015611, 0.112389]. Each trimmed mean stayed positive, while all
three simultaneous intervals included zero. Split 1 cleared these
three checks. Both splits were required.

The global lookup lost on 58 of 60 pairs in **each** split, with
positive joint lower limits in both. This result supports the choice
of a reader on this particular task. It cannot by itself attribute the
gain to the opening at long range. Calibration and recency also differ.
The mechanism and advance decisions stay negative. The conditional
[one-page test](../prompt_route/README.md) stays closed.

### Integrity and cost

There were no duplicate openings or histories. No 32-token run of a
scored suffix matched an assigned distractor or exchange partner.
Fourteen suffixes shared such a run with their **own** opening. A
shorter or noncontiguous overlap is still possible in every group.

The primary policy issued 1,413,120 earlier index lookups, 23 per
target, and maintained 24 calibrations. Typed earlier indexes averaged
8,213,254 bytes per history with a maximum of 10,373,124, excluding
the local index, model and working memory. A forecast exposed at most
100 sparse increments. This is no evidence of lower end-to-end cost.

Two fresh CPU runs reproduced all 240 histories, 120 reciprocal pairs
and both aggregate reductions byte for byte. The maximum absolute
prefix error was below 3.5 × 10⁻¹². The independent prefix bounds
held against both recent and the assigned expert.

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
