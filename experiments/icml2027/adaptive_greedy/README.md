# Streaming F2 with two levels of continuation evidence

The [CPU session](__init__.py) emits from the [unaltered F2 reader](../dual_greedy/f2.py).
It takes a prompt and advances one accepted ID at a time. The caller authenticates
the CPU checkpoint, calls `net.eval()` and keeps one arithmetic context throughout.
Use a fresh reader per stream. No training or serving entry point changes.

```python
import torch
from adaptive_greedy import Session
from dual_greedy.f2 import F2

# A 16,128-ID prompt. Give the neural reader only the final 3,840 IDs.
with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    with Session(F2(net), prompt, neural_start=len(prompt)-3840) as s:
        choices = s.predict()
        losses = s.scores(choices.adaptive)
        first = s.accept(choices.adaptive)
        continuation = [first.id, *(step.id for step in s.generate(255))]
        counts = s.work.copy()
    with Session(F2(net), prompt, neural_start=len(prompt)-3840) as s:
        replay = list(s.teacher_forced(continuation))
        assert replay[0].nll == losses
```

The prompt is a 1D integer array or iterable of 4–524,032 text IDs.
`targets` is a count from 1 to 256, default 256. The visible neural suffix
must span whole 32-ID blocks. The neural crop restarts positions at zero.
For 4K or 16K [ordinary histories](../ordinary_backoff/score.py) including
256 targets, set `neural_start=len(prompt)-3840` and `posterior_start=0`.
For [524K packed histories](../backoff_state/DESIGN.md) set **both** offsets
to `len(prompt)-3840`. Offsets are fixed for the episode. The outer trackers
always see the whole accepted history. Neither prompt scores nor target IDs
initialize the weights.

## Sequence and guarantees

* `predict()` returns the greedy IDs for `native`, `posterior`, `keyed` and
  `adaptive`. `scores(id)` returns NLLs in nats in that order. Neither operation
  updates any predictive weights. Repeated calls reuse one projection.
* `accept(id)` returns `Step(position,id,greedy,nll,exact,short,candidates)`.
  Positions are absolute and zero-based. The two flags indicate a full
  four-key match and an active short list respectively. Only after scoring
  do the posteriors update. Both indexes receive every accepted token.
  `step()` greedily accepts adaptive and `step(id)` forces an ID. The lazy
  `generate(n, rule="adaptive")` accepts any of the four rule names.
  All four decisions refer to the same prefix. Separate sessions are
  required for trajectories that diverge.
* The [pointer projection](../dual_greedy/__init__.py) retains the trained
  copy gate, pools duplicate valid IDs and renormalizes FP32 residuals in FP64.
  The [posterior](../suffix_cache/engine.py) mixes this with an expert that
  splits mass equally between the neural distribution and the longest local
  ties. The [keyed tracker](../copy_path/DESIGN.md) credits individual full
  posting positions across decisions. Only when the **full** four-ID query
  misses does the adaptive mixture offer votes from the newest four matches
  per shorter key. Votes retain multiplicity. Each shorter expert retains
  at least 31/32 of the keyed distribution.
* Each layer starts with half its sequence mass on the preceding rule.
  For each accepted prefix of this episode, telescoping conditional
  probabilities bounds each added cumulative loss by log(2) nats in exact
  arithmetic. `excess` records posterior minus native, keyed minus posterior
  and adaptive minus keyed and checks these limits after each update. No
  interior-interval or token-accuracy guarantee follows. There is no reset
  at a 32-ID commit and no continuation past the episode limit.

## Work and measurement

The default indexes are Python and NumPy. To use the two compact C++17
implementations, build once outside request timing in private temporary
directories and keep the libraries alive during use.

```python
from tempfile import TemporaryDirectory
import short_index, suffix_packed

with TemporaryDirectory() as tmp, short_index.built() as library:
    exact = suffix_packed.Library(suffix_packed.binding(tmp))
    with Session(F2(net), prompt, neural_start=left, posterior_start=left,
                 library=library, exact_library=exact) as s:
        steps = list(s.generate(256))
```

The compact indexes reserve 8 MiB for short postings and 8 bytes per
position for exact postings, 12 MiB of arrays together at 524,288. This
excludes headers, return buffers, prompt conversion, Python, weights,
neural state, projection and retained outputs. Hash collisions can increase
lookup time. The reference can use substantially more memory.

One contiguous vocabulary vector is borrowed per decision. The normalizer
uses up to 8 KiB scratch. For all four rules, tokens outside sparse support
receive a common positive multiple of vocabulary probability. Comparing
the vocabulary maximum and all sparse IDs therefore suffices. Exact
score ties choose the smallest ID. At most 32 pointer IDs and either
eight local plus full postings or twelve short postings join one vocabulary
maximum, giving at most 45 candidates. The neural head still projects and
normalizes the full vocabulary and runs a 32-slot decoder per decision.
`work` counts one lexical prefix length, one neural prefix length, emissions,
acceptances, exact queries, short queries (three per exact miss), returned
postings and distinct candidates summed over predictions. Timing a different
decision rule on this same session still computes every overlay. Use an
independent unmodified reader for a native baseline and include setup, clean
commits and release in end-to-end timing.

## Generated checks

From `experiments/icml2027`, the first command includes the compact C++ builds
under forced collisions. The second additionally requires PyTorch.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s adaptive_greedy/tests -p test_greedy.py -v
python -B -m unittest discover -s adaptive_greedy/tests -p test_f2.py -v
```

The generated comparisons check a dense independent probability recursion,
causal feedback and teacher forcing, the existing ordinary-policy likelihoods
and the original local-crop tracker. The optional tiny F2 test checks the
neural crop, clean commit and pointer decisions in FP32 and BF16 autocast.
The streaming and vectorized trained losses may differ numerically, especially
near ties. This package alone establishes no trained accuracy, evidence for
distant reasoning, latency advantage or GPU performance.
