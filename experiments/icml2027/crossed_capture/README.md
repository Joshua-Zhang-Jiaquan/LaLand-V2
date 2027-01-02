# 4K neural context with a 16K lexical tape

This CPU adapter separates the two prefix lengths for a frozen F2 replay.
The decoder receives the final 4,096 positions, including 3,840 prompt
tokens and 256 observed targets. The external lexical reader can use all
16,128 earlier prompt IDs and each subsequently accepted ID. At target j
the local and global cuts are 3,840 + j and 16,128 + j respectively.
A word enters either visible set strictly after its first occurrence.

## Interface

Inject the already verified 4,096-position Trace **class**, the vocabulary
capture function, a frozen CPU F2 model and one aligned native-endian int32
array of shape `(16384,)` with IDs in `[0, 248070)`. The adapter itself
imports only NumPy and standard library modules. The caller supplies the
model runtime, CPU thread limits, precision and disabled gradients.

~~~python
from crossed_capture import EXPECTED, capture, verify_short

r, bits4, novel16, receipt = capture(base, vc_capture, net, x)
assert receipt == EXPECTED
verify_short(x, r, bits4, novel16, short, bits_short)
~~~

The base constructor accepts a model, token array and Boolean check flag.
It must compute lexical properties and the observed-word mask from the
supplied tokens. The specialization keeps the original 4K neural extent
and sets the 256 absolute lexical ends to 16,128 through 16,383. Its
`commit`, `rotation`, `prepare`, `denoise`, `score_slots` and `finalize`
methods supply the existing checked CPU behavior. `vc_capture` takes the
trace, full token array and suffix size. Every callback is synchronous.

* `r` contains the long first-occurrence vocabulary, causal dictionary
  and lexical support scored by the actual short neural model and pointer.
  The unseen winner is relative to the long observed vocabulary.
* `bits4` is a uint16 array of shape `(4096, 640)` holding BF16
  pre-emission states. The first 12,288 lexical IDs have no neural keys
  in this output.
* `novel16` contains the long-prefix conditional grouping and labels.
  The injected trace computes the groups from raw scores after masking
  the long observed set. All copy sources are inside this set. The
  post-pointer distribution supplies the native log probabilities.
* `receipt` contains only integer counters. Keep the other three outputs
  private along with the input, source and checkpoint bindings.

## Observed call counts

| Counter | Value |
|---|---:|
| outer_commits | 16 |
| skipped_commits | 12 |
| skipped_tokens | 12288 |
| neural_commits | 4 |
| prompt_tokens | 3840 |
| suffix_tokens | 256 |
| mutation_probes | 1 |
| mutation_tokens | 256 |
| rotations | 6 |
| prepares | 6 |
| denoises | 6 |
| blocks | 136 |
| score_batches | 16 |
| scored_tokens | 256 |

The first twelve 1,024-token chunks leave the neural carry empty. The
four remaining prompt chunks have sizes 1,024, 1,024, 1,024 and 768.
The main suffix and the mutation probe both start at local offset 3,840
with the same pre-suffix carry. The probe changes positions 123 through
255 by adding 19 modulo 248,070. Both traversals are counted. All 16
score batches use the original suffix states and pointer bank. The score
counts describe outer batches and exclude any internal reference-score
checks performed by the supplied base.

For an independent query count pass the model view from
[`refinement_trial.switch.capture`](../refinement_trial/switch.py) as
`net`. After its context exits verify `view.receipt()` with the matching
mode and width 4,096, checks enabled. An intact F2 has six preparations,
twelve query projections and 136 blocks including the alternate suffix.
The adapter checks actual input chunks, offsets, phases and score masks.
The external hook counts projections.

## Independent checks and limits

`short` and `bits_short` must come from an independently authenticated
short capture of `x[-4096:]` using the same weights and query mode.
`verify_short` returns True on success and raises on discrepancies. It
checks hidden bit patterns, native fields, tied maxima, active support,
word order, dictionary masks, shared scores by ID, both int32 unseen winners
and long novelty mass. It allows an earlier lexical occurrence to move a
short-unseen word into the long seen distribution. The caller verifies
the full lexical matcher, input hashes, causal mutation controls and the
accuracy and cost of the subsequent reader.

A separate contextual read that uses historical keys for the older
12,288 tokens must account for their creation and storage. BF16 states
of width 640 for that prefix take 15 MiB in addition to the 5 MiB returned
here. Retaining just the older int32 IDs takes 48 KiB. The counters give
no inference latency estimate.

## Generated CPU tests

From `experiments/icml2027` run

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
nice -n 15 python -B -Werror -m unittest discover -s crossed_capture/tests -v
~~~

Four generated tests passed with Python peak RSS 57,880 KiB. They cover
the complete callback sequence, mutation probe, older-prefix isolation,
short-to-long vocabulary transitions, a one-bit score change and rejected
malformed inputs, masks, states and pointers. The tests use NumPy
stand-ins and do not establish parity for a trained checkpoint.
