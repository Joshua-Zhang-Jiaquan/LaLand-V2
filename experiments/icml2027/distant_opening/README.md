# Testing whether a separate index helps at long distances

[Prior decision](DESIGN.md) · [Training source checks](../tail_scope/README.md) · [Predictor](../distant_votes/README.md) · [Paired analysis](../distant_effect/README.md)

The 200,693,283-parameter F2 reader uses the same 3,840 neural prefix IDs
for every alternative and 256 scored IDs. Opening evidence can affect the
probability of each target only via the sparse predictor. The model saw
earlier positions of these training parents. This is a test of retrieval
and causal mixing on training sources. It cannot test whether long-range
neural updates were learned. No additional GPU execution or 524K evaluation
is involved.

## Environment and gates

Run from `experiments/icml2027` in the archived CPU environment.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:$DEPS"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for package in tail_scope tail_filter distant_votes distant_effect distant_opening
do
  python -B -m unittest discover -s "$package/tests" -q
done
~~~

Use the two independently retained training-source qualification receipts
only after a complete pass. The code requires a published aggregate digest
and both matching inputs from the [validator](../tail_scope/README.md).
Every source is authenticated again before resuming or replaying. The
record digests and the joint commitment to all six views have to agree
across qualification, capture and replay.

## Trained CPU run

Use the canonical round root with the saved F2 endpoint. The private
folder must initially be absent and must be distinct from both input
trees. The capture holds native and pointer-disabled conditional losses
for label verification, without token arrays. The sparse predictions use
the native stream only. Each alignment check sees all 256 labels. Keep
standard error private, including the observed receipt from the last
successful append. One row is committed per parent.

~~~bash
umask 077
args=(--pilot "$PILOT" --root "$ROUND_FOUR" --private "$OUT"
      --first "$FIRST" --second "$SECOND" --qualification "$QUALIFICATION_SHA")
python -B -c 'from historical_reader import launch;import sys;launch(["-m","distant_opening.run",*sys.argv[1:]])' \
  "${args[@]}" > "$RESULT"
python -B -c 'from historical_reader import launch;import sys;launch(["-m","distant_opening.run",*sys.argv[1:]])' \
  "${args[@]}" --receipt "$RECEIPT" --replay > "$REPLAY"
cmp "$RESULT" "$REPLAY"
sha256sum "$RESULT"
python -BS -m distant_effect --result "$RESULT" --sha256 "$RESULT_SHA"
~~~

Resume an interrupted writer with the separately witnessed prefix
`--receipt`, omitting `--replay`. The archived reader must reproduce the
pinned F2 source, sidecar, step and checkpoint. Replay recomputes every
sparse lookup and all paired summaries from the captured likelihoods.
A changed source, order, view, target range or partial case blocks
completion. Use the hypotheses and failure rule fixed before capture.
