# Timing native and calibrated serial requests

[Registered comparison](DESIGN.md) · [Prepared model](../frozen_reader/README.md) · [Joint decoder](../joint_reader/README.md)

Both native baselines and both calibrated requests use the same one-time
CPU weight preparation. The primary ratios compare paths under this common
optimization. Every timed request includes the entry and exit guards for a
fresh reader, all neural emissions, one greedy decision per accepted ID and
the clean commit at token 32. Token 33 forces a new block read.

Native and calibrated 4K paths receive the same neural input. The calibrated
16K path keeps that short neural input and uses all 16,128 accepted prompt
IDs in its sparse index. It uses eight calibration weights and disables
the older address-tracking control. Native 16K instead computes neural
state on the full input. The comparison between the two 16K paths changes
both the neural input and the prediction algorithm.

## Generated tests

Use the archived single-thread CPU environment including NumPy 1.26.4
and the trusted local C++17 toolchain. From the ICML experiment root run

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s frozen_reader/tests
python -B -m unittest discover -s calibrated_latency/tests
python -B -c 'from historical_reader import launch; launch(["-m","unittest","discover","-s","calibrated_latency/tests","-p","model_fixture.py"])'
~~~

The numerical fixture uses a generated tiny F2 and generated IDs. It
exercises all four full prompt lengths, exact and fallback reads, block
boundaries and private file replay. It cannot produce a valid measured
setup record for the 200M endpoint.

## Authorized development replay

The first six paths below have the same meaning as for
[ordinary scoring](../ordinary_terms/README.md). ORDINARY points to
the completed F2 term archive. TIMINGS must be a new private directory
outside the repository, separate from all input directories. Pass
canonical absolute paths. Keep both outputs private until verification.

~~~sh
set -euo pipefail
args=(--root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" --shared "$SHARED"
      --primary "$PRIMARY" --base "$BASE" --ordinary "$ORDINARY" --private "$TIMINGS")
driver='from historical_reader import launch; import sys; launch(["-m","calibrated_latency.run",*sys.argv[1:]])'
python -B -c "$driver" "${args[@]}" > "$CAPTURE"
receipt=$(cd "$TIMINGS" && sha256sum bind.json request-*.json | sha256sum | cut -d' ' -f1)
python -B -c "$driver" "${args[@]}" --receipt "$receipt" --replay > "$REPLAY"
cmp "$CAPTURE" "$REPLAY"
sha256sum "$CAPTURE"
python -BS -m calibrated_latency.table "$CAPTURE" --sha256 "$PIN"
~~~

Each authenticated block preserves all four clocks and the private
reference and measured traces. The untimed N4 pass also uses direct
prefix scans for both calibrated views, choosing each greedy ID before
acceptance. The measured N4, N16, C4 and C16 decisions must equal the
respective control decisions, even on incorrect answers. On interruption, verify the exact chain
against the last externally recorded commitment. A capture with
`--receipt` but without `--replay` resumes at the first incomplete
block, in the original order. Keep all completed blocks. The private
replay checks their identities, ordered acceptances, reference
agreement, CE, top-one counts, independent decimal likelihoods,
summaries and confidence intervals. It does not repeat clocks. The
standard-library renderer checks the public schema, implementation,
absolute storage, preparation boundaries and summary arithmetic against
an independently supplied pin. It cannot recover per-request clocks,
predictions or bootstrap draws from the public result.

## Released aggregate

[Measured clocks](TABLES.md) · [Aggregate result](result.json)

The measured capture and private replay gave identical public bytes. Verify the included aggregate and refresh the table in the experiment root.

~~~sh
python -BS -m calibrated_latency.table calibrated_latency/result.json --sha256 f38a83410cd7d5e4a52d915d94fa0e0b04edc8e3699668c1d904323cf3025d2b | cmp - calibrated_latency/TABLES.md
~~~
