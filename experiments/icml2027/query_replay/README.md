# Development replay of the first and next page choices

This read-only CPU diagnostic uses the retained step-512 S37 or S38
embedding table. It evaluates the timing of the discrete page choice on
the existing 40 intact development probes. It computes no answer scores
and has no role in selection, promotion or scheduling.

## Inputs and reproduction

Start at the repository root in the project environment. Set DATA to the
usual development data root consumed by evaluate.panel. Set S37_RUN and
S38_RUN to the respective retained training directories. Each needs the
step-000512.pt payload and its adjacent step-000512.json sidecar. Supply
the independently verified SHA-256 of each **public report file** from
the reviewed release. Reports are read from results/icml2027/screens.
Review each arm separately once that report is available.

~~~sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest query_replay.tests.test_replay
python -B -m query_replay --slot 37 --sha256 "$S37_PUBLIC_FILE_SHA" \
  --checkpoint "$S37_RUN/step-000512.pt" --data "$DATA"
python -B -m query_replay --slot 38 --sha256 "$S38_PUBLIC_FILE_SHA" \
  --checkpoint "$S38_RUN/step-000512.pt" --data "$DATA"
~~~

The [binding check](binding.py) verifies the frozen control source with
[training.config.identity](../training/config.py), the registered recipe
and request digest, the public checkpoint hash, the sidecar and the
embedded metadata. The bundle identities come from the [paired screen
inventory](../../../results/icml2027/screens/paired.json). Only the
authenticated embedding table is used. PyTorch opens the checkpoint
with weights_only and CPU memory mapping. No optimizer is restored or
consulted. The panel loader verifies the development file digest. The CLI
prints one aggregate JSON document. Keep inputs and individual cases private.

## Reading the aggregate

For each language, the [replay](replay.py) reproduces the exact 20 calls
to [probe](../../hl-block200/evaluate.py#L55) used by the
[control evaluator](../evaluation/controls.py#L106) at 16,384 positions.
It runs one row at a time through [sparse.route](../controls/sparse.py#L43)
with the original projection seed and commit sizes 4096, 4096, 4096 and
4064. The route at that boundary serves the first prediction. One dummy
ID opens the following block. IDs zero and one must give identical next
routes in both histories. The second history changes only the final eight
IDs to the unrelated key from the fourth prompt. All earlier tokens stay
intact. The first routes must agree exactly. The router receives neither
answer labels nor evidence coordinates.

The primary outcome is the number of cases gaining or losing the evidence
page among the **two selected pages** from first to next. The same counts
cover candidates, the shortlist and its induced regions. Each table reports
first and next hits, gains, losses, hits at both and misses at both.
Membership is independent of order. The separate next_changed_by_edit
count compares ordered IDs for the two histories, including slot swaps.
The [timing argument](../query_timing/README.md) explains why a new query
can change the next route without changing the first.

The screen used GPU BF16 autocast. This replay uses CPU FP32. Some route
operations already run in FP32 on both backends. Reduction order and
near-ties can still change decisions. The result includes published GPU
first hits, signed CPU minus GPU differences and a match flag across all
eight language and metric combinations. Report any discrepancy. Equal
aggregate counts cannot establish per-case identity. A page hit alone
does not measure attention, correct generation or recall at longer spans.

## Step-512 development result

Two independent processes per checkpoint gave byte-identical aggregates. All first-read counts matched their GPU references in each language, and all 80 placeholder pairs per checkpoint agreed. The [results](../../../results/icml2027/screens/AR-CONTROLS.md#how-much-does-the-timing-of-the-query-explain) show four additional selected evidence pages for S37 and six for S38, with zero losses. The earlier first candidate hit disappeared in each model. At the next read, neither model lost an evidence page between candidates and the final two.

| Control | Public report SHA-256 | CPU aggregate SHA-256 |
|---|---|---|
| [S37](../../../results/icml2027/screens/route-control-37.json) | `eebdfce1e8c2a02211559205df500b44f9cafa0b1c604384a30b008567856a78` | `c433e98847380d378f3f9306e49b424c41dafa02c76935444a179e7271205356` |
| [S38](../../../results/icml2027/screens/route-control-38.json) | `f6dbea25eda96665daf241c3af9228a9fa6c5111662e33b7e408bbfc12a47aac` | `b5d63431d0a823139603b64db357ed444dec6b91bcf5558e39701138d172db44` |
