# More lexical history with a short neural pass

[Registered comparison](DESIGN.md) · [Lexical index](../sketch_lexical/README.md) · [Probability rule](../sketch_compose/README.md) · [Bounded fit](../sketch_trial/DESIGN.md)

The reader can store a word before deciding to run the neural model on the last 4K tokens. It needs **no earlier neural states**. Use the lexical correction from the entire prefix, and add the difference between a recent semantic reader and a lexical reader over that same recent prefix. Limit each final change to 12 log units and recompute one normalization on at most 143 words and the residual. The short model still computes native vocabulary scores for old words.

## Reproduction

Use the approved 16,384-ID history and its [crossed capture](../crossed_capture/README.md). The 4,096 decoder states must come from a fresh start on the crop. Taking a slice of the full neural trajectory would change the question. Use the same frozen transform and L, S, F and R coefficients as in the [primary study](../sketch_trial/DESIGN.md). Supply one history at a time with one CPU thread.

```python
from sketch_local import build, compare, pool
from sketch_compose_report import summarize, render
from history_profile import bucket

panel = build(words, short_states, trace, transform, weights)
# Construct each altered panel from its own authenticated changed input.
compare(panel, changed, through=offset)
compare(panel, changed_past, through=255, local_only=True)
loss_rows, hit_rows, work = panel.observe(words, trace)
membership = bucket(words)
```

The 16K IDs have dtype uint32. The state matrix has shape (4096, 640), with either FP32 entries or the original BF16 bits stored as uint16. The lexical index stores the full accepted prefix. The local reader resets its index at the crop. In `build` the label and target score fields are excluded from the forecasts. Verification also recomputes all long lexical features with the original index and placeholder codes. The individual changes on the first document are checks on causality and isolation. Exclude them from the paired score.

After checking the independent reference records, add C, X, B and T to the eight methods. Stack each method over exactly 64 ordered documents. Each loss matrix is (64, 256) FP64, hits are Boolean and membership is uint8.

```python
summary = summarize(loss, hit, membership)
text = render(summary)
cost = pool(work_rows)
```

## Storage and tests

The two reference indexes at 4K and 16K require 7,276,616 and 6,244,416 native bytes, respectively. Their **13,521,032-byte total exceeds** the 7,424,072 bytes of a single 16K bounded index. Separate tables duplicate the lexical postings and per-word state. The short path projects 4,096 decoder states including the 256 prediction positions. The unrestricted path projects 16,384. Neither figure includes the cost of producing those states.

Run from `experiments/icml2027` with Python, NumPy and a local C++17 compiler.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for package in sketch_lexical sketch_compose sketch_local sketch_compose_report
do
    python -B -m unittest discover -s "$package/tests" -v
done
```

Generated fixtures check cumulative probabilities against dense vocabularies, the short-reader identity, causal suffix changes, a change to the older 12,288 words only, storage accounting and independent resampling for the 14 contrasts. These checks do not estimate predictive quality.
