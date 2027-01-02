# Comparing two optional CPU optimizations

[Procedure](DESIGN.md) · [Primary reader](../sketch_clock/README.md) ·
[Guarded projection](../sketch_projection/README.md) ·
[Feature packing](../sketch_features/README.md)

Use this adapter after the registered timing and its inputs are frozen.
It uses private copies of two Python functions for feature packing. The
projection variant subclasses the fitted transform, reusing its exact three
arrays. Every request calls the same registered timer and allocates a new
index. No model loads, fitting or input selection occur here.

## Setup

Use an integrated checkout with the reader and both optional implementations.
This isolated change is based on `4329a54` and depends on the source trees
for `sketch_features` from `ef464f5` and `sketch_projection` from `ba92bb6`.
Run in a fresh process on Linux with NumPy, a trusted C++17 compiler and an
executable temporary directory. Set these variables before importing NumPy.

~~~sh
cd experiments/icml2027
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
~~~

## Private input and receipt contract

Start with the first 16 complete, authenticated primary F2 requests in their
registered interleaving. Document 0 is the first English document, followed
by Chinese, math and QA. Verify the actual frozen training, primary receipt,
F2 checkpoint and document selection in the caller. Hash the exact primary
receipt file into `primary_sha256`. Supply a function `primary_request(i)`
which returns the five original inputs for document i. Keep a single
document open at a time. A generated fixture is no substitute for those
checks. The adapter has no independent access to their original source.

~~~python
from sketch_speed import identity, warm, measure, aggregate

primary = {"sha256": primary_sha256, "inputs": []}
for i in range(16):
    primary["inputs"].append(identity(*primary_request(i)))

# Freeze and externally authenticate this manifest before collecting timings.
warm()
records = []
for i in range(16):
    record = measure(i, *primary_request(i), expected=primary["inputs"][i])
    records.append(record)  # privately persist only the complete, verified document
summary = aggregate(records, primary)
~~~

* The call `identity(words, states, trace, transform, weights)` takes the
  same fields as the registered reader before its policy argument. Use a
  materialized in-memory trace of numeric arrays, the original
  `sketch_trial.projection.Transform` and all four fitted heads. Keep all
  inputs unchanged during the synchronous call. The words are uint32,
  states are a 16,384 by 640 matrix of uint16 BF16 patterns or FP32 values.
* Identity records bind the complete row and suffix as little-endian uint32,
  state matrix, every used numeric trace array, fixed projection signs,
  fitted transform and LSFR coefficients. The trace fingerprint must match
  the words. Array digests include dtype, shape and a checksum over exact
  C-order bytes. Offline identity and audit operations can inspect all
  targets. Each forecast still sees only the registered prefix inputs.
* Warm the compiler, index, projection and reader on all eight combinations
  of the generated fixture. The first `measure` also warms automatically if
  necessary. Warm explicitly before loading large inputs. Every timed pass
  is followed by an untimed `sketch_clock.verify` using the original
  transform. The wrapper also checks projected coordinates and codes on
  every chunk separately and rechecks the input identity at document end.
* Each complete document includes ordered arm and policy names, full phase
  clocks in nanoseconds, calls, zero ticks, memory inventory, audit errors,
  projection and outcome digests, and a canonical record SHA-256. The
  outcome digest covers returned arrays, both pass logs when present, and
  the registered candidate digests over IDs, sizes, features, scores and
  representatives. A separate S checksum must match the first stage of R.
  Source binding covers upstream Python and C++ files, the adapter's four
  Python modules and its design document.
* Persist the ordered manifest and document receipts privately as two JSON
  files. Authenticate their exact file bytes independently. The record
  checksum detects damage and does not authenticate its own issuer. Resume
  only from an externally authenticated consecutive prefix, in the same
  order and environment, with a fresh warm-up after process restart.
  Keep row digests and private case records out of published artifacts.

## Deterministic reduction

Provide the private manifest and records paths and the expected file SHA-256
values from the authenticated run ledger. The command verifies both supplied
files and all document bindings. It emits one compact sorted aggregate JSON
object on stdout without reloading states or invoking the compiler.

~~~sh
nice -n 15 python -B -m sketch_speed "$primary" "$primary_file_sha256" \
    "$records" "$records_file_sha256"
~~~

The output's `primary_sha256` is the manifest's reference to the already
verified primary receipt. The manifest and records digests in the output
cover canonical JSON with sorted keys and compact separators. These may
differ from the raw file digests used on the command line. The measurement
order is deterministic. New experimental clock samples will naturally
differ from an earlier pass.

## Reading the aggregate

For each policy, `timings` contains per-arm phase totals, zero ticks, calls
and full request times for each clock. In `changes`, values above one favor
the second implementation in each named comparison. Use `discordant` to
identify conflicting directions and inspect `zero_ticks` for intervals
below timer resolution. `eligible_prompt_rows` measures the numerical
certificate, including rows which can still fall back for a small eligible
batch or projection cancellation. The single-row suffix projection uses
the original path.

`memory_bytes` describes one request. Index, resolver, fixed arrays and
returned diagnostic payloads are checked separately in every cell. The
reader has no new persistent document arrays. The table also reports
prompt projection input and output block sizes and the maximum temporary
packing arrays by policy. An S proposal has at most 79 candidates and an
R proposal at most 111. Each packer call uses at most 236 bytes per slot
plus 24 bytes for its counts. These figures exclude alignment copies,
stack space, exponent masks, fallback copies, BLAS workspace, the checked
Batch, Python objects and compiled code. They do not measure peak resident
memory. A shared host, one ordering per document and repeated audits between
requests limit interpretation. These timings exclude neural state and
score generation, vocabulary selection and entropy.

## Generated verification

~~~sh
nice -n 15 python -B -m unittest -v sketch_speed.tests.test_report
nice -n 15 python -B -m unittest -v sketch_speed.tests.test_serial
~~~

The five reducer tests generate deterministic counters for 128 slots and
exercise the exact ordering, ratios, clocks, authentication, tamper
rejection and JSON command. The serial test executes eight measured cells
on one generated mixed-range example after the eight warm-up cells. It
checks byte equality, forced projection fallback, altered inputs and
unchanged original bindings. All six tests passed with one thread. The
two Python processes peaked at 44,896 and 90,460 KiB respectively. The
fixture and synthetic counters support implementation checks only.
