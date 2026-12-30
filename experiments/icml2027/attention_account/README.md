# S34 dense and S35 sliding-window attention accounting

This diagnostic compares one instrumented training update at step 2 with the separate throughput profiles of updates 21–120. It uses the Python standard library. Each input directory contains its original `execution-16384.json`. Keep traces private. Run from the repository root and use two new output paths for independent readbacks.

```sh
export PYTHONPATH="$PWD/experiments/icml2027" OMP_NUM_THREADS=1
REPORTS=results/icml2027/screens
python -B -S -m unittest attention_account.tests.test_account
python -B -S -m attention_account build --reports "$REPORTS" --dense "$S34_DIR" --window "$S35_DIR" --out "$FIRST"
python -B -S -m attention_account build --reports "$REPORTS" --dense "$S34_DIR" --window "$S35_DIR" --out "$SECOND"
cmp "$FIRST" "$SECOND"
python -B -S -m attention_account verify --reports "$REPORTS" --result "$FIRST" --sha256 "$PIN"
```

Each build prints its SHA-256. Retain an independently reviewed digest as `PIN`. Add both trace directories to `verify` with `--dense` and `--window` to repeat the operator and worker checks. Public verification checks the digest, canonical bytes, full screen receipts, recipe, geometry, phase totals and throughput arithmetic. Independent recovery of individual operator counts and unmodeled floating outputs requires the private traces.

## Arithmetic

* Each profile's replay digest binds the execution file. The checker sums the merged operator counters by phase, reproduces all seven totals and checks the sum of the eight worker matrix counts. The output omits operator inventories, per-rank details and instrumented durations.
* [Packed training](../training/train.py) assigns four 16,384-token rows per rank. The [control stack](../controls/network.py) has 28 layers, ten query heads and two key/value heads of width 64. Forward and backward each cover every layer. Gradient-enabled replay covers layers beyond the first 12 for S34 and six for S35. Other operations in that phase can include loss recomputation.
* [Dense attention](../controls/attention.py) uses the causal upper-left triangle. For S35 each 128-query tile receives 1,151 keys. The group limit is the floor of 2²⁴ divided by (4 × 10 × 128 × 1,151). Two tiles share a call. The explicit mask exposes up to 1,024 keys including the current token. The tracer counts the entire tile rectangle. Pair counts describe one sequence and one query head.
* The [logical FLOP convention](../training/attention.py) charges four head-widths per counted pair in forward and replay, and ten in fused backward including score reconstruction. Rectangle FLOPs count every slot before causal savings. Unmodeled floating outputs count elements whose arithmetic is unknown. Each ratio divides S35 by S34.

The 100-update training rate uses total positions divided by summed synchronized update seconds. The counters describe ATen operations. GPU instruction counts, kernel durations and causes of throughput differences remain undetermined. This report has no ranking or admission role.
