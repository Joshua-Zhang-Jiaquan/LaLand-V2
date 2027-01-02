# One index for calibrated and adaptive prediction

[Joint C++17 index](../joint_postings/README.md) · [Calibrated predictor](../calibrated_cache/DESIGN.md) · [Original adaptive decoder](../adaptive_greedy/README.md)

A session owns the index for one accepted stream. It borrows one fresh
neural reader with an empty state. The reader owns the model. Calling
`predict` twice before acceptance returns the same answer and performs
one lookup and one neural emission. Calling `scores` then costs a sparse
evaluation of the requested ID. Only `accept` commits the token, advances
the weights, mutates the neural cache and updates all four key lengths.
On a failed mutation discard the neural reader. A session closes its index.

## Use with F2

In a controlled CPU environment supply the trained model in eval mode
and 16,128 accepted text IDs. Let `accepted` be up to 256 more tokens.

~~~python
from dual_greedy.f2 import F2
from joint_postings import built
from joint_reader import Session

with built() as lib, Session(F2(net), prompt, library=lib,
                             neural_start=12288, controls=False) as s:
    for y in accepted:
        greedy = s.predict().calibrated
        nll = s.scores(y).calibrated
        step = s.accept(y)
        assert step.scores.calibrated == nll
~~~

The example leaves 3,840 prompt IDs for the neural state. The 16K index
sees the full prompt. To generate freely call `s.generate(n,rule="calibrated")`
on a fresh session and consume that iterator. A single trajectory can
compare predictors on the accepted history. Free generation needs one
fresh session for each policy.

The default `controls=True` additionally tracks the original adaptive
posterior. Set it to False to remove that state and its predictions.
Both modes expose the native and calibrated decisions. They borrow one
dense projection, normalize it in tiles and compare at most 45 distinct
IDs. Only the top vocabulary ID, up to 32 neural pointer IDs and up to
12 sparse successors can maximize probability. Every other ID receives
the same positive multiple of its vocabulary probability. Ties among
candidates go to the lowest ID. The trained pointer is present in every
path. The calibration retains eight log weights and no source credit.
The index still retains positions.

## Checks

Run from the ICML experiment root in a trusted C++17 build environment.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s joint_reader/tests -v
python -B -m unittest discover -s joint_postings/tests -v
~~~

Generated tests check dense normalization and choices, independent
high-precision losses, the original adaptive decoder, exact and shorter
matches, arbitrary accepted tokens, forced collisions, repeated queries,
invalid transitions and a full 256-token trajectory under both modes.
The 16K index arrays take 256 KiB. This excludes the 200 bytes of native
control and output storage, temporary copies, allocator, reader, model
and Python state. Tests cover tiny projections and generated prompts.
The adapter alone supplies no speed, trained weight or long-range result.
