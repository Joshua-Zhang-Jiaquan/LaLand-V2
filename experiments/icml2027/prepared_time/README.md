# Reuse BF16 weights for the 131K reader

[Study design](DESIGN.md) · [Clock, conversion and storage tables](TABLES.md) · [Prepared reader](../prepared_incremental/README.md) · [Decoder differences](../incremental_time/README.md)

**Preparing the weights once per request reduced median paired CPU time by 26.47% with the original decoder.** This comparison changed only weight handling. All emitted logits, pointer terms, postings, decisions and losses matched on both generated inputs within that decoder. The baseline uses PyTorch's BF16 autocast cache. Preparation, prefill, 64 predictions and synchronous request cleanup all enter the comparison.

| Step 11,394 F2, two queries | CPU median through first decision | CPU median for 64 decisions after prefill | CPU median total |
|---|---:|---:|---:|
| A · Native cache | 4.948 s | 10.204 s | 14.877 s |
| B · Native cache and incremental decoding | 4.924 s | 8.527 s | 13.196 s |
| C · Prepared weights | 4.867 s | 6.145 s | 10.929 s |
| D · Prepared weights and incremental decoding | 4.878 s | 4.436 s | 9.212 s |

The registered A/D process time ratio was **1.608×**, with four observations from 1.593 to 1.622. The corresponding paired median reduction was 37.81%. Median elapsed-time ratio was 1.633×. We computed percentage changes within orders, then took the median. The ratio through the first prediction was only 1.015× on CPU. Savings were concentrated in subsequent decisions. Per-phase medians need not add up to the overall median.

## Which change preserves predictions?

Keep the original block calculation for evaluation. Path C is the strongest faster candidate here with exactly matched traces against A. B and D matched each other. Both use the incremental body that changed one greedy decision in the [no-hit comparison](../incremental_time/TABLES.md). The A/D result measures a different numerical implementation.

On the original reader, separate untimed probes counted 64 casts of the sliced table and 4,211,733,891 converted parameter values per request. A fresh prepared replica converted 200,603,011 values at setup and zero during prefill and decoding. The setup included the full table. The prepared tensor payload occupied an additional 382.96 MiB with the source still resident. The native cache also holds copies. The difference in peak memory was not measured.

Only one generated repeated sequence entered timing. The reader had a full 130,816-ID lexical and neural prompt at batch one on one shared CPU thread. A second generated sequence had no exact lexical matches. Both used forced inputs. No inference about production latency, H100 throughput, language quality, or other prompts follows from these checks.

## Reproduction

From `experiments/icml2027`, install the research dependencies and use the same pinned reader as in the [earlier comparison](../read_time_131/README.md). The public verifier checks the inputs, source versions, recorded paired decisions, trace comparisons, counted casts, body work, placement of all four warmups and 16 timings, and recomputed clock ratios. Reproducing the individual traces takes the original checkpoint.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s prepared_time/tests -v
python -B -m prepared_time.table --sha256 58c3dead749e14e84f32ff9cf9de6101aee6edcbcf06fb507a354bae12c6cf93 | cmp - prepared_time/TABLES.md
~~~

Use a fresh private destination when measuring on the training mount. The checks run before the warmups. Native and prepared paths alternate by the four registered orders. The clock readings depend on host conditions.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m", "prepared_time.run", *sys.argv[1:]])' --root "$ROUND_FOUR" > "$PRIVATE_OUTPUT"
~~~
