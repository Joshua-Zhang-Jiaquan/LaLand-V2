# Comparing two values after successful retrieval

[Measurements](TABLES.md) · [Two records](DESIGN.md) · [Four records](BINDING.md) · [Aggregate](result.json)

The models learned which two IDs are plausible. **None learned the comparison at this budget.** Each fit recovered the two requested pages throughout training and on every unmodified probe. All four readers answered 48/96 questions correctly at each length. None solved all four versions of even one new two-record family. Their final mean losses of about 0.6932 nats are close to the loss of a fair binary guess. The output head still scored all 96 IDs.

On the four-record check the same fitted models all answered 96/192 correctly. Within each layout the correct answers change with both the query and the assignments while the value counts stay fixed. Each reader failed every complete layout. Neither a repeated update of the state nor the continuous diffusion variant resolved this failure. The exercise fixes the update budget and uses a single training seed. A different objective, more learning or better access to the two values could change the result.

The two numbers for correct answers refer to different panels. The primary unit is a quartet of questions on one background. The second panel has 12 layouts of 16 dependent questions. The 640- and 1,280-position versions reuse backgrounds. Intervals resample matched families within length. Small NLL differences can be far below the accuracy resolution. See [paired effects](TABLES.md#paired-effects).

## Reproduce the CPU check

Run from `experiments/icml2027` in a training environment. The recorded fits used PyTorch `2.8.0a0+5228986c39.nv25.06`. Run on CPU with no input corpus. Choose a private scratch directory outside the repository for `PRIVATE`. This recipe verifies the generated inputs, every run digest and the aggregate. Results can depend on CPU kernels and library versions. If a digest differs, keep the new run separate.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
out=$(mktemp -d "${PRIVATE:?}/equality.XXXXXXXX")
files=()
pins=()
for arm in P1 P2 D1 D2
do
  path="$out/$arm.json"
  python -B -m equality_probe.run --arm "$arm" >"$path"
  files+=("$path")
  pins+=("$(python -BS -c 'import json,sys
print(json.load(open("equality_probe/result.json"))["training"][sys.argv[1]]["sha256"])' "$arm")")
done
python -BS -m equality_probe.summary --inputs "${files[@]}" --sha256 "${pins[@]}" >"$out/report.json"
cmp "$out/report.json" equality_probe/result.json
python -BS -m equality_probe.table --sha256 2827792843bd9872afb74029e14b6ff00f64bc0f401a0195486b967bc580ee5c | cmp - equality_probe/TABLES.md
python -B -m unittest discover -s equality_probe/tests
```

The [runner](run.py) verifies causal isolation by changing dummy future IDs, checks row permutation and compares full logits after both memory paths are disabled. The [reducer](summary.py) checks fixtures, controls, fits and coverage before producing aggregate statistics. The tiny generated task uses no saved research checkpoint. It gives no estimate of production language loss, GPU performance or usable context length.
