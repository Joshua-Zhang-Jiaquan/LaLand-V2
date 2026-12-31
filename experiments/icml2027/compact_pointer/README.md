# Rebuilding the second pointer only where the pages change

[Registered design](DESIGN.md) · [Timing and score record](step-10882.json) · [Original shared decoder](../scope_mix/README.md)

At F2 step 10,882, the compact implementation reduced time spent rebuilding the alternate pointer by **58.8%** in the single-thread CPU comparison. It reproduced every tested field and target loss exactly. The timing starts once the decoder and archive are available. It excludes search, the main decoder, training, and output projection. We have no corresponding GPU or whole-inference speed measurement.

## What was measured

The same 36 reciprocal training pairs give 144 histories and 1,152 blocks. An alternate page tuple occurred in 75 blocks across 52 histories. The original implementation rebuilt all eight blocks in those histories, 416 in total. The compact version gathered only the 75 changed blocks and restored their entries after computing the new pointer. The other 92 histories skipped both alternatives. Each changed history had a warmup in each implementation and six paired trials in alternating order.

| Estimate | Full time / compact time | Paired 95% interval |
|---|---:|---:|
| Median per history, pooled | 2.424 | [2.349, 2.491] |
| Full call first | 2.250 | [2.187, 2.308] |
| Compact call first | 2.639 | [2.550, 2.720] |
| All six repetitions summed | 2.532 | [2.405, 2.671] |

The sums of per-history medians were 104.509 ms and 43.108 ms. Reversing order changed the magnitude of the ratio, so neither order alone estimates the primary comparison. The intervals resample 36 reciprocal pairs within domain, conditional on the recorded CPU timings. They omit machine-to-machine variation and repeated timing campaigns.

## Correctness

All eight address fields matched, including validity, page IDs, projected keys and pointer scores. Each primary, secondary, mixed, deployed and disabled NLL vector had 36,864 targets, including 2,400 for changed blocks. There were zero bit differences in these arrays. Eight future-target mutations passed. Across 256 dense checks the maximum NLL error was below 2 × 10⁻¹⁵. These results concern implementation equivalence. They cannot resolve whether two address ranges improve language modeling.

## Reproduction

Use the historical reader environment with a single CPU and BLAS thread. The private input paths are the original step-10,882 training and scoring archives. Data access follows [the shared decoder protocol](../scope_mix/README.md). Run the following from the experiment directory for an authenticated replay. The final command requires the recorded timing files. A fresh timing run produces new measurements and a new receipt.

~~~sh
python -B -m unittest discover -s compact_pointer/tests
args=(--root "$ROUND_FOUR" --pilot "$PILOT" --step 10882
      --source "$PRIVATE/source-131-10882" --expected b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a
      --source-receipt 0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff
      --dense "$PRIVATE/scope-mix-10882" --dense-receipt 6cecc10db3afecbf279498b60593d98d9017c8ad71cdf38084785c87e4ccc87e
      --private "$PRIVATE/compact-10882" --replay
      --receipt 274b44eab6c35506382a26b479a32e751de0d4b4a599ca3218aa22e957996fc5)
python -B -c 'from historical_reader import launch; import sys; launch(["-m","compact_pointer.report",*sys.argv[1:]])' \
  "${args[@]}" | cmp - compact_pointer/step-10882.json
~~~

To collect fresh observations replace the private output path by a new empty directory, omit `--replay` and `--receipt`, and use `compact_pointer.capture`. Store the final printed receipt separately. On a restart supply only a previously witnessed prefix receipt. Per-pair timings, score arrays and example contents stay private.
