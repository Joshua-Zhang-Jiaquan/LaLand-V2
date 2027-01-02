# Short keys on shared 4K text

[Preregistered design](DESIGN.md) · [Original four-reader comparison](../shared_stages/README.md) · [Source tracking](../copy_path/DESIGN.md) · [Backoff rule](../backoff_state/DESIGN.md)

Use the same 16 ordinary development texts and the five unchanged native
likelihood streams. The main comparison subtracts adaptive loss from keyed
loss. The common simultaneous band covers the five reader gains. Tracking,
the fixed prior and the gap to Qwen are descriptive.

## Reproduce

Run from experiments/icml2027 with the original CPU environment. The
synthetic tests use NumPy 1.26.4, no models or private records.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s backoff_shared/tests -q
~~~

For authorized private replay, use the same five local paths as
shared_stages.paired. PILOT locates the development panel. PRIMARY and BASE
supply the tokenizers. ARCHIVE contains the historical receipts and all four
shared-stage folders ending in -11778. OVERLAY contains the original Qwen
and F2 term receipts. Choose a fresh OUTPUT stem outside the repository.

~~~bash
set -euo pipefail
for pass in 1 2; do
  python -B -c 'from historical_reader import launch; import sys; launch(["-m","backoff_shared.run",*sys.argv[1:]])' \
    --pilot "$PILOT" --primary "$PRIMARY" --base-dir "$BASE" \
    --archive "$ARCHIVE" --overlay "$OVERLAY" > "$OUTPUT.$pass.json"
done
cmp "$OUTPUT.1.json" "$OUTPUT.2.json"
sha256sum "$OUTPUT.1.json"
~~~

The isolated historical validator imports Torch for CPU receipt and
FP32 consistency checks. No checkpoint root, inference callback or archive
write mode is supplied. The four boundaries and receipts come from the
pinned public all-reader record. A private copy of the evaluator observes
the inputs to its unchanged grader. The prior aggregate must reproduce
byte for byte before the new diagnostic starts. The old 9,728 student
call serves only as a replay check.

For the public Markdown table, supply a reviewed result file and its
independently recorded SHA-256. Only the Python standard library is needed.

~~~bash
python -BS -m backoff_shared.table "$RESULT" --sha256 "$PIN" > backoff_shared/TABLES.md
~~~

The checker verifies code commitments, native and online anchors, the F2
gaps, count identities, contrast arithmetic, bound summaries and decisions.
Recomputing individual prefix losses or bootstrap draws requires the
authenticated private inputs.

## What changes

* Both new layers run after the original online cache. Keyed tracking
  reuses its four-ID postings. On a miss, the three shorter keys can
  supply additional votes. Their adaptive and fixed versions share B,
  the full keyed trajectory. The fixed column means a fixed prior on
  backoff channels, distinct from the historical half-copy control.
* Every posting is checked against a visible-prefix scan. The predictor
  checks the actual 4K cursor in addition to the original maximum length.
  Independent probability products verify tracking and short-key scores.
  Errors are maximum absolute token NLL differences in nats. Prefix
  excess includes the reset value zero.
* Work counts describe one traversal on the shared tokenization. Entry
  counts include each indexable successor processed during prefill or
  append, including the final accepted target. Posting counts describe
  what the queries returned. Costs exclude the neural reader, sorting,
  likelihood audits and repeated offline verification. No performance
  or memory benchmark follows.
* All 4,096 target positions enter the paired analysis. Document signs
  use exact FP64 mean differences as in shared_stages. Token signs apply
  a 1e-12 nats tolerance. The analysis uses one training seed and a reused
  panel at a 4K scoring width. It cannot test use of earlier history.
