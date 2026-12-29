# Sparse memory and state-loop implementation audit

These checks exercise the native training and development paths on synthetic CPU tensors. [The numerical receipt](evidence/cpu.json) contains tiny-model comparisons, parameter names, implementation hashes and device metadata. No data packet, checkpoint, job or held-out examples are inputs.

## Results

| Differential check | Largest observed discrepancy |
|---|---:|
| Surviving background against explicit FP64 exclusion, relative L2 | 2.30e−7 |
| Key, value, forget and write gradients against FP64, relative L2 | 3.91e−7 |
| State-loop gradients against a dense FP64 reference, relative L2 | 3.97e−7 |
| End-to-end gradient against online replay, FP32 relative L2 | 5.58e−7 |
| End-to-end gradient against online replay, CPU BF16 relative L2 | 0.003225 |
| Normalized objective across both precisions, absolute | 9.54e−7 |
| Same cuts with and without activation checkpointing, absolute | 0 |
| Future-token intervention and live-prefix score difference, absolute | 0 |

The reference uses the research implementation at `a721636`, verified through `training.config.identity("research")`. The tiny overrides mirror the [campaign matrix](../campaign/matrix.py) at `f777c07` with lexical anchor 17. There are 27 research variants from 07 through 33 and one synthetic stress combination of gates, flat AR and persistent latent diffusion. The stress case has no campaign slot. All measurements use CPU execution. These checks establish numerical behavior of the exercised cases. They cannot establish training quality, H100 equivalence, long-context recall or throughput.

## What was checked

- [Sparse exclusion](recurrence.py) builds every write and explicitly multiplies all subsequent forget gates before summation, omitting recency and both exact pages. Four policies, 78 pages and uneven cuts of 4, 68 and 6 cross a 64-page tile. The probe compares gradients of both the complete and excluded states. Extreme FP32 cancellation remains possible when a promoted contribution dominates.
- [State refinement](state.py) materializes a dense 32 by 32 slot matrix and a serial carry. It shares the model weights and Gaussian draws, computes the remaining equations independently in FP64, and compares both outputs and vector-Jacobian products. Deterministic R=2 calls one tied cell twice. During training latent R=2 calls it four times, twice for the live path and twice for the auxiliary velocity targets. The previous carry enters after the rounds. It influences the readout and the next carry, while the new proposal is independent of it.
- [Online replay](online.py) prepares an unknown block from the strict prefix, evaluates the decoder with the original corruption, computes the target probability including duplicate pointer matches, and commits the completed clean block once while keeping gradients. It reuses native encoder and decoder layers. At the last query, 12 pages of history let the evidence reference enumerate all eligible negatives. The 224-token fixture uses three plain rows, one linked row, four answer positions, a 5% answer coefficient, 5% routing where supervised and 1% state loss where active. Per-row seeds are 106–109. The teacher is a frozen random tiny model.
- Each precision compares this reference to packed execution with policy `(1,37,1)` and checkpointed 64-token segments in groups of two. Eight cases also accumulate four singleton backward passes with global denominators, for 64 comparisons per precision. In those eight cases, repeating the four-row stream without checkpointing matched the checkpointed forward and gradients exactly. BF16 errors in the table compare different execution shapes.
- [Protocol checks](protocol.py) mutate a scored token and all later clean tokens at position 131. All 28 plans, selected pairs and scored logits stayed unchanged. Partial live reads matched the parallel score. Additional tests cover block starts, partial prefixes and the last slot. [A scalar lexical reference](tests/test_lexical_reference.py) compares the two newest distinct previous pages per feature, exact overlap reranking and recency fallback against packed, uneven and online cuts in 17, 24 and 30.
- Reversing the frozen teacher targets changed the auxiliary loss by up to 0.01076 and auxiliary gradients by 0.000198. Token CE and its gradients stayed identical. Targets received no gradients. The bare release builds a CPU-only `refiner.target_basis` even inside a different default-device context. Meta construction shows this for 200M and 1B. The separate [launch adapter](../ops/latent_train.py) at `ebdcad0` moves the fixed projection to the student's device at registration. This audit checks the bare implementation and does not execute that adapter.

## Interpreting paired comparisons

**Initialization.** The same integer seed pairs the streams. Layer construction order also consumes random draws. On tiny models 08 versus 09, 10 or 11 and 17 versus 21 changed four shared pointer tensors. Pairs 21/22, 21/23 and 21/33 changed 12 common tensors each. Pair 23/24 changed 13. Shared initial values were identical for 08/14, 08/17, 17/25, 17/27, 21/28, 21/31 and 21/32 after remapping flat layers. Treat single-seed effects as system comparisons. These observations alone cannot allocate a performance difference to initialization or the proposed mechanism.

**Resident control.** At query page 18, a 16-page FIFO excludes label 0 and keeps label 3. The synthetic evidence loss in 20 is zero for the former and positive for the latter. In 08 both labels contribute. Changing labels leaves token predictions untouched. The FIFO therefore changes both the candidate set and usable routing supervision. The two additive corrections 08 and 18 implement the same mathematical exclusion in different reduction orders. Arm 19 retains duplicated historical contributions by design.

## ID 24 sensitivity proposal

Preserve the original development report. [The independent seed reference](seed_reference.py) demonstrates a separate paired sensitivity check. The original linked scorer uses seed 42 during clean prefill, then a query-specific seed for the final latent read and token reveals. This can matter for persistent latent diffusion. The two synthetic questions showed maximum absolute changes of 0.04342 in the carry, 0.00943 in the plan and 7.40e−5 in first-slot scores, with identical pages and no generated token changes. Both deterministic persistent 22 and local latent 23 were invariant. This is a mechanism check, with no estimate of the effect on trained models.

1. Reuse the historical clean pieces `0:a[0]`, `a[0]:a[1]`, … through the current question's answer boundary `a[q]`. Earlier completed answers remain in context. Set `r = 210000 + 10000 * language_index + 100 * doc_id + q`.
2. Keep the historical incremental path `m.commit(piece, state)`. Independently rebuild from an empty state for each question using `m.commit(piece, state, seeds=r)` on **every** original cut. The seed changes between queries. Sixteen questions require 136 aligned commit calls compared with 16 historical incremental calls.
3. In each condition call `linked._read(m, state, r, "learned")`. Require identical selected pages, shortlist and induced regions. Only then expose the target to `linked._score(m, prepared, r, target, stale)`. Reuse each prepared bank and reveal seed for any head-off comparison.
4. In the single-key controls use `r = 9000 + 20 * d + j` for both the aligned prefill and `m.predict(state, seed=r)`. Preserve every control's clean prefix. The ordinary language scorer already uses seed 42 consistently. Absolute latent counters still differ when the same suffix moves to a different context offset.

## Reproduction

Run from the repository root with a local copy of the native commit. Only Python sources are extracted. The output path must be new.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
native=$(mktemp -d)
git archive a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802 -- \
  ':(glob)experiments/hl-block200/*.py' \
  ':(glob)experiments/icml2027/architecture/*.py' \
  ':(glob)experiments/icml2027/controls/*.py' \
  ':(glob)experiments/icml2027/evaluation/*.py' \
  ':(glob)experiments/icml2027/training/*.py' | tar -x -C "$native"
export PYTHONPATH="$native/experiments/icml2027:$native/experiments/hl-block200:$PWD/experiments/icml2027"
python -m mechanism_audit.audit --out "$native/cpu.json"
python -m pytest -q -p no:cacheprovider experiments/icml2027/mechanism_audit/tests
```
