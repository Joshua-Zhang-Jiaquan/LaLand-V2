# D2 decoder replay in the full distributed step

[Registration](DESIGN.md) · [Isolated results](../unit_summary/TABLES.md) · [Decoder](../decoder_replay/README.md) · [Row integration](../replay_row/README.md)

[New numerical and timing results](TABLES.md) · [Billing](../graph_account/TABLES.md) · [Work and remaining cost](../replay_work/MEASURED.md)

**137,633 positions/s**, 1.7529× the strict control. Both eight-H100 diagnostics completed on the same immutable release at seed 42. All five numerical checks were exact, including restart. In the separate 20+100 timing run, every input and metric record agreed with the strict control and the three saved full-state digests agreed. The measured clock covers complete distributed updates on generated inputs. It excludes initialization. No natural-language model was retained or credited.

## What changed

In the [earlier strict comparison](../stable_device/TABLES.md), the
state_device candidate was compared with the original model. Here
**state_device is the control**. The only new path adds decoder graph
replay and preserves the ordinary vocabulary implementation. Both use
the same global batch, two rows per rank, teacher and D2 model.
The original reporting schema is unchanged, so interpret the n and c
labels using this release's manifest and these arm definitions.

The [two-rank CPU result](../replay_audit/result.json) was reproduced
twice, including all five exact comparisons and the saved second update.
The actual [six-update worker adapter](../replay_six/cpu.json) reproduced
the same full witness. The [timing adapter](../replay_rate/README.md)
matched both CPU reference steps and their event stream. These are
small generated Gloo runs. They cannot establish parity or timing on H100.

The separate [clock observer](../step_breakdown/cpu.json) preserved the
unmodified trajectory on 16 CPU updates. It does not run in this study.

## Reproduction

Use one thread, hidden GPUs and the [historical package environment](../generated_device/README.md).
Run from `experiments/icml2027`.

```sh
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for d in graph_device replay_six replay_rate replay_audit step_breakdown
do
  python -BS -m unittest discover -s "$d/tests"
done
for d in decoder_replay replay_row
do
  python -B -m unittest discover -s "$d/tests"
done
python -BS -m replay_audit | cmp - replay_audit/result.json
python -BS -m replay_six.smoke | cmp - replay_six/cpu.json
```

## Hardware evidence

This package contains no scheduler client. The [launcher](entry.py)
requires an authenticated pre-existing attempt and the matching immutable
release under `python -IBS`. The [ledger check](allocation.py) requires
all four earlier diagnostic settlements. Each [rank](rank.py) verifies
the release, previous decision, environment and input identity.
The numerical comparison must clear all five checks exactly and
reproduce the earlier measured student's state before a separately
reviewed throughput allocation can start. Count graph creation in
elapsed billing. Instantaneous setup allocations can precede reset
of the per-update memory counters. Do not combine timing and arithmetic
peaks into a service guarantee.

The [reducer](bundle.py) reconstructs all evidence from authenticated
private records. `replay(folder, ticket, expected)` verifies a numerical
attempt and all earlier dependencies. `replay_timing(folder, arithmetic,
ticket, expected)` verifies a timed attempt, all 120 observations, and
the earlier numerical run. Use independent manifest and receipt digests,
compare the repeated outputs byte for byte and account for actual charges
separately. Keep raw logs, state, rank observations and worker paths
outside the repository. Neither method returns authority to train.
