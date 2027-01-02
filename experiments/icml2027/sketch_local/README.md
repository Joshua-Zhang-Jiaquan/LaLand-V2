# More lexical history with a short neural pass

[Registered comparison](DESIGN.md) · [Lexical index](../sketch_lexical/README.md) · [Probability rule](../sketch_compose/README.md) · [Bounded fit](../sketch_trial/DESIGN.md)

The reader can store a word before deciding to run the neural model on the last 4K tokens. It needs **no earlier neural states**. Use the lexical correction from the entire prefix, and add the difference between a recent semantic reader and a lexical reader over that same recent prefix. Limit each final change to 12 log units and recompute one normalization on at most 143 words and the residual. The short model still computes native vocabulary scores for old words.

## Decision on 64 familiar development histories

**Keep longer lexical lookup with a short decoder as a candidate for cost testing.** Local semantic search and longer lexical memory each improved predictions in this bounded reader. Updating the second address with feedback did not clear its test. The full contextual reference remains substantially stronger.

[All twelve paths and fourteen contrasts](TABLES.md) · [Aggregate evidence](result.json) · [Interactive comparison generator](viewer.py) · [Full-window control](../sketch_trial/README.md)

Each row used the same F2 checkpoint at step 11,778. The model saw a 4K crop from a fresh state unless the table specifies 16K. Each of 64 histories contributed 256 accepted targets. Loss is in nats per target. Correct counts are greedy next-token hits.

| Reader | Neural window | Lexical history | Loss | Correct |
|---|---:|---:|---:|---:|
| LR · Local feedback | 4K | 4K | 3.049427 | 7,374 |
| C · Calibrated copy | 4K | 16K | 3.034984 | 7,540 |
| GL · Lexical only | 4K | 16K | 3.004065 | 7,522 |
| GS · One semantic lookup | 4K | 16K | 2.974253 | 7,597 |
| GF · Two fixed lookups | 4K | 16K | 2.971380 | 7,564 |
| GR · Feedback | 4K | 16K | 2.969543 | 7,556 |
| B · Full-window bounded feedback | 16K | 16K | 2.957583 | 7,568 |
| X · Contextual, local keys | 4K | 16K | 2.778280 | 8,106 |
| T · Full contextual | 16K | 16K | 2.640240 | 8,252 |

* **Two sources of evidence.** With a 4K neural window, extending lexical history saved 0.079884 nats for GR against LR [0.013979, 0.145788]. Adding the local semantic correction to global lexical memory saved 0.034522 against GL [0.017682, 0.051361]. The two positive lower limits and gains above 0.01 passed the registered joint criterion. GR also beat C by 0.065441 [0.024256, 0.106626].
* **Cost candidate.** GR trailed B by 0.011960 [0.000147, 0.023773], within the prespecified 0.05 margin. B still won on loss. Shortening this neural pass changes both the neural evidence and the reader composition. The experiment cannot isolate a pure window effect or establish a speedup.
* **Feedback remains unresolved.** GR saved 0.001836 against GF [−0.001979, 0.005652] and missed both requirements. GS had 41 more hits than GR. X beat GR by 0.191263 [0.129519, 0.253006] and T beat GR by 0.329304 [0.260205, 0.398403]. Reducing the decoder window alone cannot explain the shortfall against X.
* **Additional history.** Of the 0.079884 total gain, 0.060854 came from words with a previous occurrence inside the crop. For 946 targets last seen more than 4,096 positions back, GR fixed 38 mistakes and introduced four. Their contribution was 0.024128 [−0.001320, 0.049575], which failed the joint check. First occurrences contributed −0.005875 [−0.007351, −0.004400]. The other 24 boundary targets contributed 0.000777. Contributions use all 16,384 targets as denominator.

These are joint 95% limits for the fourteen registered loss contrasts, resampling histories within domains 20,000 times. Hits and domain differences are descriptive. Chinese supplied the largest mean gain from extra lexical history at 0.196624 nats and 96 additional correct predictions. The panel has been used for method development. It cannot support held-out, 524K or cross-seed claims.

### Reproduction and limits

Both CPU passes and both reductions agreed. The adapter first stopped on a dependency loaded from a different checkout, before recording a document. Both copies matched the same source digests. Loading the registered path first resolved the identity check. Seven suffix edits and one older-prefix edit on the first document passed, with zero maximum error. Each local law matched its direct implementation. The 16K comparison uses the [ordered correction](../sketch_layout/README.md) for B.

GR used at most 77 listed words on this panel, clipped one correction on each of 33 targets and made no probability repairs. The reference implementation kept two index allocations totaling 13,521,032 bytes. Model weights, native scoring, workspaces and host objects are separate. A [shared-index implementation](../sketch_shared/README.md) has a different cost boundary.

From `experiments/icml2027`, generate a self-contained page with per-domain controls.

```bash
OPENBLAS_NUM_THREADS=1 python -B -m sketch_local.viewer > lexical-window.html
```

The command checks the result digest, the parent records and their fitted source, recomputes the public table and checks the reported independent error bound for fourteen contrasts. Reproducing the paired samples requires access to private traces.

## Implementation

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
