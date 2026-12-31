# Faster decoding with the original attention dimensions

[Protocol](DESIGN.md) · [Timings and work counters](TABLES.md) · [Full aggregate](trained-11394.json) · [Trace comparison](../attention_numerics/README.md)

**Retaining both attention dimensions preserved every tested decision and still saved time.** On a single CPU thread the prepared reader needed 10.874 seconds with the original decoder and 10.143 with the incremental decoder. The primary C/D ratio was 1.0641. All four measured orders favored D, with ratios from 1.0604 to 1.0776.

| Change | Median paired process CPU saving | Median paired elapsed saving |
| --- | ---: | ---: |
| Incremental projections with prepared weights, C to D | 6.02% | 7.20% |
| Prepare once with the original decoder, A to C | 23.76% | 22.92% |
| Both changes together, A to D | 28.65% | 28.00% |

The native autocast baseline used 14.238 median CPU seconds. Compare all four paths in the same measurement. We took the median of the four within-order time reductions. Neither the ratio of the path medians nor a sum of savings gives this statistic.

The two changes together increased CPU time to prepare and prefill by 2.94%. They saved 43.51% during the 64 decisions. Time through the first prediction fell by 1.70%. Most of the advantage therefore came after the first prediction. A new replica took 382.96 MiB of tensor storage in addition to the FP32 source. Native autocast can also hold weight copies. These figures do not measure peak memory.

Keep D as the CPU candidate for further comparison. In the two validation cases it preserved every forced output trace and all 128 freely generated decisions. Keep the [original reader](../read_time_131/README.md) as the reference in scoring. The [numerical comparison](../attention_numerics/TABLES.md) explains why testing the repeated prefix alone could miss an error.

## What the comparison measures

The timed prompt is a generated 130,816-ID history that repeats an earlier continuation. The sparse index sees the entire prefix. The trained F2 reader at step 11,394 uses both queries. A request includes preparing the reader, prefill, two blocks of 32 forced tokens and synchronous release. Each prediction precedes acceptance of the next ID. Times exclude loading the common checkpoint. One warmup per path precedes four counterbalanced orders. Ratios use observations from the same order.

For a separate validation, we recorded complete outputs from all four paths on the same prompt and another generated prompt without exact matches. The checks include the logit and pointer vectors, retrieved entries and predictions. We also let the baseline and the prepared incremental path choose the next 64 tokens themselves on each prompt. Agreement on these two cases does not guarantee agreement for all inputs or devices.

These are measurements on one CPU thread at batch one with BF16 autocast. They do not estimate H100 performance, natural language quality or throughput under concurrent requests. The [prior timing comparison](../prepared_time/README.md) used variable attention shapes. Its incremental paths differed from the original on one of the greedy decisions.

## Reproduce

Run the public checks in `experiments/icml2027` with the research dependencies. The table verifier checks the registered source files, accepted-token traces, timing order and integer clock values. The [measurement procedure](DESIGN.md) additionally needs the original checkpoint.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s aligned_time/tests -v
python -B -m aligned_time.table --sha256 761011dd19bccd85f66be7fab09d2a56c998f665e25441b1cca76c7751065246 | cmp - aligned_time/TABLES.md
~~~

Use a fresh file outside the repository to repeat the measurements on the original training mount. Expect clock times to vary.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m", "aligned_time.run", *sys.argv[1:]])' --root "$ROUND_FOUR" > "$PRIVATE_OUTPUT"
~~~
