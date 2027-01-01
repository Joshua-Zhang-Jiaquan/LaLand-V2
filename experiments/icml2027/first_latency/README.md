# Timing the native first read

[Timing table](TABLES.md) · [Aggregate timings](result.json)

On eight pairs, using one read reduced CPU time for block preparation in every pair. The median paired saving was **0.827 ms**. This step ran once per block. Including prefill and eight forced predictions, the median ratio of two-read to one-read CPU time was 1.00586, ranging from 0.91749 to 1.02963. A shorter preparation step did not yield a consistent end-to-end saving. Decoder recomputation dominated both paths. The benchmark ran alongside other CPU workloads. The recorded ranges describe the observed pairs.

Reproduce the table with `python -BS -m first_latency.table first_latency/result.json --sha256 58862ab4a0209f363cf2e7959ff7dc7c9f6c93929c3ef40fbcb4a62312ea1f4f | cmp - first_latency/TABLES.md` from `experiments/icml2027`.

The [fixed plan](DESIGN.md) compares the two-read endpoint with the native
one-query view of those same trained weights. This is separate from the
[ordinary development comparison](../first_read/README.md) and uses only
generated inputs. The [historical launcher](../historical_reader/README.md)
authenticates the original reader snapshot. The timing command additionally
checks the terminal boundary, current sidecar, model SHA-256, recipe and cursor.

## Replay

Run in `experiments/icml2027`. The first test uses no numerical libraries.
The second test needs CPU Torch and generates a tiny model and both prompts.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -BS -m unittest discover -s first_latency/tests -p test_report.py
python -B -c 'from historical_reader import launch; launch(["-m","unittest","discover","-s","first_latency/tests","-p","test_tiny.py","-v"])'
~~~

Use the canonical absolute cycle-four directory for the trained run. Record
the digest separately before regenerating tables.

~~~bash
python -B -c 'from historical_reader import launch; import sys; launch(["-m","first_latency.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" > "$RESULT"
sha256sum "$RESULT"
python -BS -m first_latency.table "$RESULT" --sha256 "$RESULT_PIN"
~~~

A run includes four native warmups, four explicit-round controls and 16
measured requests. Each measured request starts with a fresh state. Native
slot scoring includes the trained pointer. There is no additional suffix
predictor. The reference recomputes the decoder for each forced token.
Block preparation includes routing and the refiner. Its time cannot be
attributed solely to a query projection.

The public checker reconstructs durations, ratios and differences for both
clocks, and checks order, counts, control signatures and source hashes.
A fresh run must reproduce native and explicit-round signatures on its
own hardware. The two paths need not agree with one another. Record the
host and numerical environment when comparing repeats. Timing dispersion
on two generated prompts does not quantify language quality or serving cost.
