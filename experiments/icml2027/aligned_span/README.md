# Matched reader costs across two neural spans

The [protocol](DESIGN.md) fixes four combinations of context and query count. Each candidate uses the same full lexical index, a fresh BF16 replica and fixed attention dimensions. The primary ratio divides total process CPU time in D by time in A within each of four orders. The verifier checks the entire run, including excluded warmups.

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
