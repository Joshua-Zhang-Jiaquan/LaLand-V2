# Replaying a sparse request with frozen weights

The [registered comparison](DESIGN.md) uses generated prompts with trained
F2 at step 11,778. The [streaming adapter](../adaptive_greedy/README.md)
computes four greedy choices on one accepted prefix. Both native runs use
the same sparse pointer projection. The two adaptive paths pay for all four
choices, including every keyed and short-key update. Both build fresh
compact indices inside each timed request. One reader commits aligned
blocks in chunks of up to 4,096 prefix IDs. Only accepted IDs update state.
The prompted continuations are fixed across executions. Free-running
predictions can follow different trajectories.

Run from the ICML experiment root, with Python 3.11+, NumPy, PyTorch and
a C++17 compiler. Run the generated tests before the trained comparison.

~~~bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s adaptive_greedy/tests
python -B -m unittest discover -s adaptive_latency/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","adaptive_latency.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" --private "$FRESH_OUTPUT" > "$RESULT"
sha256sum "$RESULT"
python -B -m adaptive_latency.table "$RESULT" --sha256 "$RESULT_PIN"
~~~

Use absolute canonical paths for the immutable round directory and a
nonexistent private directory. The trained runner checks the checkpoint,
sidecars and historical reader. It authenticates the upstream source and
records commitments to the compiler, shared libraries, adapter source and
generated controls. It compares both compiled indexes against the ordinary
reference implementation before measuring. It requires exact equality of
all decisions and losses, including native equality with the neural crop.
Output commitments exclude timing. The public result contains the controls'
digests and both clocks per request. Publish no raw prompts or predictions.

An interrupted process can resume only from the last private receipt with
`--resume "$RECEIPT"` and the same paths, inputs and build. Retain the full
prefix of measured rows. Recheck every control, then take the next unmeasured
request. A partial file or unrecognized receipt stops replay. Keep prior
files private. All times end before the final request teardown. Preflight,
model loading, compilation, hashing, explicit garbage collection and disk
operations are outside measured regions.

The primary analysis takes the median of twelve paired CPU time ratios.
Blocks are paired by fixture and pass. Draw four blocks with replacement
within each fixture, combine the twelve ratios and take the median. Use the
2.5 and 97.5 percentiles over 10,000 replicates. This estimates run-to-run
variability for a narrow generated workload, with wall and CPU time reported
separately. See the [language evaluation](../ordinary_backoff/README.md)
for actual ordinary text targets.
