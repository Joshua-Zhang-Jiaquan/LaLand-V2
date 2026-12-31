# Does a fresh decoder repeatedly convert its own weights?

Freeze this diagnostic before measurement. Use the historical cycle-four F2
step 8,954 and the exact synthetic [reader cost D](../reader_cost/DESIGN.md)
request. The prefix has 65,280 IDs, two reads, a full lexical index, and
64 teacher-forced IDs spanning two commits. Use one CPU thread, batch one,
inference mode and CPU BF16 autocast. Do not read training or evaluation
examples. Require the archived fixture and every replay's decision digest,
posterior loss, lexical hits, alignment and actual query counts to agree.

## Contrast

U follows the reference with the native autocast cache disabled. R changes
only emission. It lazily remembers BF16 versions of eligible FP32 linear
weights and biases, including exact tied parameter views, for this request.
Leave embeddings, disabled-autocast paths, activation handling, prefill and
commit untouched. Preserve the model and discard all copies on exit.
Check equality of raw logits and copy terms as well as accepted decisions
in tiny generated cases, including changed future tokens and block resets.

Warm U then R. Measure complete fresh requests in orders UR then RU without
dispatch observers or phase timers. Primary descriptive contrast is the
paired U/R process CPU time for the whole request. Also report wall time,
prefill, first prediction, next 63 and both paired values. Include lazy
cache creation and release. Exclude model loading, GC between requests,
fixture generation, agreement checks and output. Never replace a slow run.

## Attribution

Separately run U then R with clocks around each accepted step, the neural
denoiser and vocabulary logits. The residual includes all other work such
as reading, copy, sparse scoring and committing. Finally run U, native
autocast cache enabled under inference mode (T), then R, observing actual
FP32 to BF16 ATen copy operations from parameter storage during each emit.
Split conversion counts, logical output bytes and instrumented CPU time
by denoiser, vocabulary and other emission. Report retained BF16 storage.
Exclude prefill and commit from the cast probe. Require direct evidence of
the tied vocabulary conversion and its reuse before claiming reduction.

Keep observer costs separate from clean request timing. Copy observations
include dispatch overhead and neither measure physical memory traffic nor
explain all timing differences. This fixed synthetic workload cannot
establish serving demand, GPU performance or an accuracy improvement.
No production path, model, training process or promotion gate changes.
