# Matched reader costs across two neural spans

The [protocol](DESIGN.md) fixes four combinations of context and query count. Each candidate uses the same full lexical index, a fresh BF16 replica and fixed attention dimensions. The primary ratio divides total process CPU time in D by time in A within each of four orders. The verifier checks the entire run, including excluded warmups.

## Trained F2 at step 11,394

**Prompt length dominated CPU cost in this workload.** In [four paired orders](TABLES.md), running two queries with 130,816 neural prefix IDs took 1.2847 times the total process CPU time of one query with 65,280 IDs. This is the registered primary comparison. It changes both settings.

At two queries, cutting the neural prefix to 65,280 IDs saved a median of 22.14% of total CPU time across the four orders. Both paths searched the same complete 130,816-ID lexical history. The longer prefix took 1.9621 times the prefill CPU time and 0.9917 times the CPU time for the 64 decisions. A separate comparison using one query gave 2.0161 and 1.0085, respectively. The prefill difference explains most of the full request difference.

At fixed length, two queries divided by one took 1.0053 times as long at the shorter span and 0.9824 at full span. Even the full-span prefill times differed by 2.4%, although neither path executes a query during prefill. A small difference in total time cannot establish the cost of another query in isolation.

## Scope and controls

All eight combinations of generated input and path passed the native numerical checks. The 20 sequential timing requests, including warmups, ran in the same reader process. The supervising shell stopped during the numerical checks. The reader processes continued. Their process identities and open output files were verified before monitoring resumed. No request was restarted or discarded. Other CPU work shared the host. The median elapsed-time ratio for the primary comparison was 1.3386.

The result describes the generated request and one CPU thread. It does not establish GPU speed, the best context for language modeling or a gain for one trained architecture over another. Both query counts here use the same F2 weights. See the [separate training comparison](../terminal_cost/TABLES.md).

## Reproduction

Rebuild the report directly from the [aggregate measurements](trained-11394.json) in the experiment directory.

~~~sh
python -BS -m aligned_span.table --archive aligned_span/trained-11394.json \
  --sha256 dca683484057cf8afda90cfca808980aad5ac053fb0bcfdb0a69a944812545e7 | cmp - aligned_span/TABLES.md
~~~

Run from `experiments/icml2027` with the project dependencies on the Python path. The generated tiny tests do not require a checkpoint.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s aligned_span/tests -v
```

The separate measurement command takes the authenticated round-four root. It reads only the registered F2 boundary and generated requests. Send its standard output to a new local file. The table command requires an independently recorded SHA-256 of that file.

```sh
python -B -m aligned_span.run --root "$ROOT" > "$RESULT"
python -BS -m aligned_span.table --archive "$RESULT" --sha256 "$PIN"
```

The runner first checks both generated inputs against each corresponding historical decoder. It recomputes postings and probability distributions, hashes every vocabulary logit and pointer term, checks two complete carry snapshots and counts the actual projection calls. Dense comparisons and conversion probes stay outside the measured requests. The warmup and every measured request reproduce the audited decision signature. No cross-process clocks enter the ratios.

The standard-library verifier checks source and archive identities, trace agreement, storage and work counts, timestamps and paired statistics. The aggregate archive stores commitments to private intermediate tensors. Independently regenerating those commitments requires the original checkpoint. Neither passing the generated checks nor a low timing ratio establishes language-model quality or deployment performance.
