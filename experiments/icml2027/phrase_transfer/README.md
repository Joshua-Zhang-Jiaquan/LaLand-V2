# Natural transfer of phrase postings

[Design and decision rule](DESIGN.md) · [Synthetic antecedent](../../../results/icml2027/screens/PHRASE.md) · [Original language study](../../../results/icml2027/screens/SHARED.md)

The driver verifies the ordered 4K and 16K lexical and protected pairs and the support-only statistics against the original CPU text packets. It replays the selector and the fixed lookup on each new protected pair. No language-model checkpoint is loaded. Only the clean prefix enters retrieval. The evaluator then uses the next four IDs to score the frozen choices. Keep the parent packets, selector and two independent fit files private.

* [The driver](worker.py) uses the original postings and the independent direct-pair oracle. Original and incremental modes use selector batch widths eleven and seven. The published proof digest covers post-decision scores, ordered routes and decisions.
* [Support scoring](support.py) independently recovers the eligible pages with a raw-ID scan and an aligned byte search. The two-page rule excludes the last visible page. An eight-ID key needs four following slots on the same page to be eligible. A four-ID match alone can occur anywhere within a selected page.
* [Estimation](estimates.py) keeps entire documents paired across arms and lengths. Positive change means a higher incidence of the named flag, including error flags. Conditional rates use their own denominators. Absent support is left undefined. The registered decision requires the lower bound for lexical recovery to exceed zero and no decrease in the four-ID coverage count at either length.

Run the offline comparison at the repository root. Set the variables to the already verified private artifacts, the existing development root and a fresh owner-only directory outside the checkout. No case-level measurements are exported.

```bash
set -eu
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q --import-mode=importlib -p no:cacheprovider experiments/icml2027/phrase_transfer/tests
pin=a53f9aadd59488df5ef655c827f7ac5eacfaec0d0c9d3dfed036afe07c6f5ba9
test "$(python -m phrase_transfer.worker identity)" = "$pin"
for mode in single stream
do
  python -m phrase_transfer.worker "$mode" --expected "$pin" --data "$DATA" \
    --selector "$SELECTOR" --gate-a "$FIT_A" --gate-b "$FIT_B" \
    --native "$NATIVE_PACKET" --protected "$PROTECTED_PACKET" \
    --out "$PRIVATE/phrase-$mode.json"
done
cmp "$PRIVATE/phrase-single.json" "$PRIVATE/phrase-stream.json"
```

Index work counts describe separate, fresh prefix queries. In particular, adding insertion counters across blocks would overcharge a streaming implementation that reuses its state. A change in lexical coverage is a property of raw text reachability. It is insufficient to claim a change in model accuracy, adaptation or runtime.
