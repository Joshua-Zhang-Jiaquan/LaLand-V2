# Does an explicit interaction connect retrieved values?

[Protocol](DESIGN.md) · [Full results](TABLES.md) · [Aggregate](result.json) · [Original readers](../equality_probe/README.md)

**No improvement on this generated task.** All six fits found both requested pages on every intact probe. Each answered 48/96 questions at both two-record lengths and 96/192 with four records. Every intact four-question group at four records had exactly two correct answers. No reader solved all 16 questions of even one of the 12 layouts. The one- and two-step versions of Product tied both matched controls.

The [extra term](reader.py) normalizes slot weights separately within the two retrieved pages. Sum averages the resulting value vectors. Squares averages their elementwise squares. Product multiplies the vectors elementwise. This compares an explicit multiplicative interaction with two alternatives, each of which can still depend on both values through the prefix and shared query. All three route gradients into the existing pointer gate even with direct copying disabled. The [original](../equality_probe/DESIGN.md) has no such extra path.

The second transition reuses the same condition. Removing feedback at fixed weights leaves the new term in the condition. Removing the term leaves the original feedback enabled. Each comparison uses the same backgrounds, labels and final fit. The layout counts are descriptive paired observations. They provide no estimate over independently trained seeds. The additional normalizations, weighted reads and projection cost compute even with no new model parameters or retrievals. No GPU speed, natural-language or production result follows.

## Reproduction

Set `PRIVATE` to a private scratch directory outside the repository. From `experiments/icml2027` use the same environment as the [original comparison](../equality_probe/README.md). The published aggregate records all six input hashes. A failed digest check means the new fits need a separate report.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
out=$(mktemp -d "${PRIVATE:?}/pages.XXXXXXXX")
files=()
pins=()
for arm in P1 P2
do
  for op in sum squares product
  do
    file="$out/$arm-$op.json"
    python -B -m page_comparison.run --arm "$arm" --operation "$op" >"$file"
    files+=("$file")
    pins+=("$(python -BS -c 'import sys,json
print(json.load(open("page_comparison/result.json"))["training"][sys.argv[1]]["sha256"])' "$arm $op")")
  done
done
python -BS -m page_comparison.summary --inputs "${files[@]}" --sha256 "${pins[@]}" \
  --baseline equality_probe/result.json >"$out/report.json"
cmp "$out/report.json" page_comparison/result.json
python -BS -m page_comparison.table --aggregate page_comparison/result.json \
  --sha256 6c61571a62b3e8b20400644f4ed1f257e0c38ad351ccc46e217e2ebbd8dacf5d | cmp - page_comparison/TABLES.md
python -B -m unittest discover -s page_comparison/tests
```

The [reducer](summary.py) uses the original aggregate for the reference readers. Its new-versus-original differences are differences of means. Separate original runs would be needed to reconstruct intervals from the public files alone.
