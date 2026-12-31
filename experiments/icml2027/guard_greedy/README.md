# Guarded greedy F2 reference

The CPU adapter connects the [trained pointer interface](../dual_greedy/f2.py)
to one [guarded history reader](../history_guard/README.md). It changes no
training, serving or evaluation path. The checks below use generated weights
and token IDs.

## Calling the adapter

Supply a fresh CPU F2 reader around an authenticated model in evaluation
mode. Use a single arithmetic context for the entire session.

~~~python
import torch
from dual_greedy.f2 import F2
from guard_greedy import Session

with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    session = Session(F2(net), prompt, start=len(prompt) // 2, targets=256)
    steps = list(session.generate(32))
    output = [s.id for s in steps]
    losses = [s.nll.guarded for s in steps]
~~~

The example crop is illustrative. The zero-based start stays fixed and must
leave at least four visible IDs. Each step returns the accepted ID, greedy
ID, base and guarded NLL in nats, and candidate counts. For teacher forcing
use `session.teacher_forced(ids)`. Both histories receive exactly the accepted
ID after scoring. The guard updates from the accepted ID's pointer-enabled
neural NLL. The native F2 reader prepares one read per 32-slot block and
commits completed blocks in order. Neither action resets the guard.

A recipient has one budget of 1 to 256 targets. Exhaustion raises an error.
Start a fresh reader and session to reset. Each restart costs a new quarter
bit of worst-case cumulative log loss against the buffered posterior on the
same accepted IDs. The bound applies to prefixes within one session. It says
nothing about quality on different generated continuations.

## Numerical scope

The existing [FP64 scorer](../dual_greedy/__init__.py) borrows the logits,
scans the full vocabulary with at most 1,024 doubles of scratch, renormalizes
the gate and pointer, and pools duplicates across valid addresses including
ID zero. The guarded distribution scales that base and adds at most four
lexical increments. Outside both sparse supports every probability is the
same positive multiple of the vocabulary probability. Comparing the smallest
vocabulary maximizer, up to 32 pointer IDs and up to four lexical IDs therefore
suffices. Exact computed ties go to the lowest ID. The online path has no
vocabulary-width copy vector. The independent diagnostic materializes dense
probabilities and separately rescans the visible history.

The [earlier FP32 comparison](../sparse_greedy/README.md) failed its score
tolerance despite matching IDs. The [trained decoder check](../decoder_checks/README.md)
also recorded differences from native normalization. FP64 agreement here is
relative to the emitted logits and pointer terms. Rounding near a tie can
change a decision. The diagnostic records native differences separately.

## Generated checks

From the repository root run the following with one CPU thread.

~~~sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s experiments/icml2027/guard_greedy/tests -v
python -B -m guard_greedy.tests.test_tiny
~~~

A seed-42 tiny model used a 92-ID prompt, two forced IDs and ten greedy IDs.
Two emitted IDs completed the first open block. All 48 decisions across
FP32 and BF16 autocast with one and two queries matched the dense FP64
oracle. Maximum accepted-ID NLL error was under 9 × 10⁻¹⁶ nats. At the first
position after a separate clean commit, all four native base IDs matched and
the maximum native score difference was under 3 × 10⁻⁷ nats.

Each run used 12 emissions, 12 index lookups and 190 distinct candidates
summed across steps, at most 21 per step. The two prepared blocks required
two query calls in single-query mode and four in two-query mode. These counts
exclude validation and forced replay. Separate generated fixtures cover every
ID across 256 predictions and the 37-candidate limit at 248,070 vocabulary
entries. No throughput, model quality or deployment claim follows.

For a separate generated-input check on caller-verified CPU weights, keep
the model exclusive while temporary query-count hooks are installed. The
diagnostic returns aggregates and leaves checkpoint selection to the caller.

~~~python
from guard_greedy.diagnostic import compare

with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    reports = [compare(net, queries=n) for n in (1, 2)]
~~~

## Trained weights on synthetic IDs

We repeated the [same diagnostic](trained.py) in two clean processes with
the checkpoint at step 10,882. The [reports](trained-10882.json) matched
byte for byte. Each row contains 12 greedy decisions. We forced the first two
accepted IDs and accepted the remaining ten greedily. The sparse path agreed
with the dense oracle for all 48 decisions. Replaying accepted IDs reproduced
each trace. Each row used 12 lookups and 185 candidate evaluations with a
peak of 21. It still projected 12 full vocabularies, or 2,976,840 logits.

| Precision | Query count | Query calls during decoding | Max dense difference, nats | Native difference at first token after commit, nats |
|---|---:|---:|---:|---:|
| FP32 | 1 | 2 | 4.45 × 10⁻¹⁶ | 0.00005111 |
| FP32 | 2 | 4 | 4.72 × 10⁻¹⁶ | 0.00005091 |
| BF16 | 1 | 2 | 7.78 × 10⁻¹⁶ | 0.00005034 |
| BF16 | 2 | 4 | 8.89 × 10⁻¹⁶ | 0.00004880 |

The dense differences are rounded up. Native and reconstructed base
predictions selected the same ID at the one checked block boundary in each
row. The small nonzero native differences leave open the possibility that
a near tie would change the chosen ID. One generated prompt cannot measure
language quality, long-context use or throughput.

Use the [historical reader environment](../historical_reader/README.md)
from `experiments/icml2027` with a local, authenticated checkpoint.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","guard_greedy.trained",*sys.argv[1:]])' \
  --root "$ROUND" | cmp - guard_greedy/trained-10882.json
~~~
