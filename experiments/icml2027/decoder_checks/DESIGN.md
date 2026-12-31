# Does the bounded augmented decoder work with trained F2?

Freeze before measuring any trained decoder output. Only the existing
F2 step 8,954 seed 42 checkpoint at the published payload digest and
deterministic synthetic token IDs are in scope. No conversation, prompts
from a benchmark, raw corpus, or additional model tuning. Run inference
on a single CPU thread in BF16 with the native parameters and autocast
cache disabled. This procedure cannot grant a promotion.

## Inputs

At each aligned length 4,096 and 65,280, generate independent arrays of
length aligned + 28 with NumPy PCG64 seeded by 42 plus the aligned
length. Sample from IDs 16 through 8,191 inclusive. Replace 16 trailing
IDs by a fixed motif from the first 64 tokens, and preserve its original
four following tokens as the forced continuation. The first 4 tokens
cross the block boundary. Continue with 6 online greedy outputs. The
expected motif has no competing full match. The larger prefix supports
a match beyond the last 16K, with every lookup under a 65,536 horizon.

## Checks

- Reverify the prior registered development profile, checkpoint digest,
  parameter count, seed and device. Use only the frozen two-query model.
- Verify the adapter's complete neural greedy ID against native predict
  at every position given the same history. Commit the reference state
  independently from full clean blocks. Compare observed and native-winner
  log probabilities. Require all greedy IDs and a maximum discrepancy of
  0.0002 nats. Retain that discrepancy even on a pass. The reference
  rounds through FP32 and may vary across devices.
- Compare the ID and probabilities of all four candidate scoring rules
  with an independently normalized dense FP64 vector including duplicate
  pointers. Obtain the lexical distribution by a direct scan through
  visible IDs. Require all IDs and 1e−10 absolute tolerance on the
  emitted and neural-winner losses. Recompute the prior separately from
  the accepted sequence. Verify no future token enters the query.
- Reconsume the ten accepted IDs under teacher forcing from a new
  session and require identical per-step records. Verify that greedy IDs
  equal emitted IDs during generation. Include no generated text, prompts
  or per-case scores in the public summaries.

Success establishes a small trained decoder implementation check only.
Latency, transfer, energy, natural generation quality, learned adaptation,
long-document benefit and task accuracy are outside this check.
