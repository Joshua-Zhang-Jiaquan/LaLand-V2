# A matched continuation cache without carried source positions

[Registered comparison](DESIGN.md) · [Streaming weights](__init__.py) · [Independent products](reference.py) · [Original ordinary comparison](../ordinary_backoff/TABLES.md)

This follow-up keeps the same 4K neural reader, trained pointer, sparse
lookup and accepted histories as the original ordinary comparison. It
separates two questions. Can a small interpolation model compete with
the entire adaptive policy? Does the original allocation among tied
positions help even when total copy probability and previous state stay
fixed? A change in the first measurement cannot identify the second.

## Online use

The caller owns the causal posting lists, the neural reader and its
authenticated crop. Use absolute visible-prefix positions in one
coordinate system. The following loop uses the Python reference indexes.
The same interface works with the packed and short C++ indexes.

~~~python
from backoff_state import EMPTY
from calibrated_cache import State

s = State()
for _ in range(256):
    assert exact.position == shorter.position
    row = exact.lookup()
    group = EMPTY if row else shorter.lookup()
    p = s.predict(row, group, exact.position)
    # The application chooses or observes the next ID after seeing p.
    y = int(choose(p))
    loss, s = p.observe(y, float(native_nll(y)))
    neural.append(y)
    exact.append(y)
    shorter.append(y)
~~~

Start once per 256 scored targets. On shorter-key misses both indexes
still advance. The reader sees only its own neural crop. `p.base` is
the multiplier on the native probability and `p.atoms` contains
`(token, probability_increment)` tuples. Use `p.loss(id, native_nll)`
to score any candidate without changing state. Use `p.constant` with
the same arguments to score the descriptive fixed-strength control.
The native NLL must include the original pointer.

All other IDs receive the same positive multiplier. To decode greedily,
score the union of the vocabulary argmax, valid pointer IDs and
`p.atoms`, breaking exact ties toward the lowest ID. The
[projection helper](../dual_greedy/__init__.py) supplies native losses
from the actual reader. The index uses the same number of lookups and
successors in each matched view. The streaming calibration stores eight
FP64 log weights, equivalent to 64 bytes in a packed representation.
Four update on an active gate. The original uses two log odds, four
short-key log weights and up to four position weights and addresses.
Both retain the full token indexes. These are logical counts, excluding
bookkeeping, Python allocation, model storage and transient work. The
offline audit scans prefixes and repeats high-precision arithmetic.
Its runtime does not estimate decoder speed.

## Authenticated replay

From `experiments/icml2027`, reuse the immutable parent directories
and externally witnessed final term receipt. The original historical
validator needs its own CPU PyTorch and tokenizer environment. The new
score, tests and statistics use NumPy and the standard library. No
reader is constructed. The caller should retain logs under private custody.

~~~bash
python -B -c 'from historical_reader import launch; import sys; launch(["-m","calibrated_cache.run",*sys.argv[1:]])' \
  --pilot "$PILOT" --root "$ROOT" --private "$PRIVATE" --receipt "$RECEIPT" \
  --endpoint "$ENDPOINT" --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" \
  > "$RESULT"
python -BS -m calibrated_cache.table "$RESULT" --sha256 "$RESULT_SHA256"
~~~

The observer uses local function bindings to inspect the exact ordered
lists returned to the parent. It rejects a changed original aggregate
before returning any summary. Only whole-panel and domain aggregates,
code and source commitments are returned. The public verifier checks
the registered identities, support and entry counts, loss identities,
intervals and decisions. The private replay is required to rederive
per-target probabilities and paired draws.

The [independent calculation](reference.py) propagates unnormalized
sequence probabilities for all four fractions per gate. It also propagates
the original keyed masses before conditioning on each ID. Replacing the
total positional offer by its frequency-weighted share at that step
gives the carry control. It leaves the original next-step state unchanged.
A 10⁻¹² threshold applies to total variation distance between pooled
distributions and to observed loss changes separately. Cumulative and
conditional discrepancies must stay within 2 × 10⁻¹⁰ nats.

## Generated tests

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s calibrated_cache/tests -v
~~~

A positive result on the reused panel concerns conditional likelihood.
For an ID with no extra sparse vote, both overlays assign at most its
native probability. Changes on those IDs compare relative penalties.
They cannot establish learned generalization, distant reasoning or
better free generation.
