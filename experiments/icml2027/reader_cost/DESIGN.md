# Cost of the shorter F2 path including the complete lexical index

Registered before any timing of this comparison. The pilot expanded
the visible neural history from 16,128 to 65,280 tokens before a
256-token continuation. The [accuracy comparison](../read_tradeoff/README.md)
fixes lexical history at the full length. This test asks which cost
changes remain when the index is actually built and decoded from.
The archived [trained-weight check](../decoder_checks/README.md) checks
the underlying sparse decoder separately.

## Workload and treatments

Use real F2 step 8,954 on a single CPU thread with BF16 autocast and
no autocast parameter cache. Prefix and accepted IDs are generated,
never from research datasets or sealed benchmarks. Draw 65,280 integers
in [16,8192) using NumPy PCG64 at seed 42. Transfer IDs at offsets
32 through 47 to the final 16 prefix positions. Reuse the 64 IDs at
offsets 48 through 111 as the teacher-forced continuation. These are the
first two complete 32-token blocks of the measurement window. This
deliberately makes the far lexical match active throughout and charges
decoding and committing both blocks. The model sees each ID only after
computing its greedy decision.

A is short and one read, B is short and two reads, C is full and one
read, D is full and two reads. Keep the trained parameters identical.
Compute the one-read branch by executing the existing rounds=1 call.
No masking of an already computed second branch. Verify actual calls
to the query projection. Crop the neural prefix by an exact number
of 32-token blocks and reset its position to zero. Supply the entire
visible sequence to the same Python lexical index for every treatment.
Use horizon 65,536, prefill the model in chunks of at most 4,096 IDs
and use one caller at batch one. Score each slot through the trained
copy and lexical heads, compute the greedy decision and update the odds
and index with the accepted token. Use a fresh reader for each run.

## Clock and order

Run A, B, C and D once as warmups. Measure four balanced orders
ABDC, BCAD, CDBA and DACB. This places every treatment once in every
position and each ordered predecessor pair once. Compare total process
CPU time per request as the primary cost. Also report prefill, first
prediction after prefill, prefill plus first prediction, the remaining
63 predictions and elapsed wall clocks. Show medians, ranges and all
four paired D/A ratios. Time inside inference mode after model loading,
with hooks installed equally. Exclude setup of the timing harness,
fixture construction, model loading, cleanup between cells, reference
checks, hashing and report I/O. Include construction of each index,
neural prefill, all model calls, normalization over the full vocabulary,
candidate search, likelihood and commit. Match every cell's generated
decision digest and loss summary across warmup and all four repeats.
Require both neural lengths to retain the motif in the lexical index.
Do not replace slow observations. Fail on a changed decision, missing
match, changed order or unexpected projection count. Do not truncate
a partial run into a timing estimate.

The hardware, model, serving batch, forced suffix length and synthetic
retrieval rate are specific to this check. Shared-host timing is noisy.
Results can motivate accelerator work but establish neither a GPU
throughput improvement nor natural language quality. No training
worker, promoted checkpoint or qualification rule changes.
