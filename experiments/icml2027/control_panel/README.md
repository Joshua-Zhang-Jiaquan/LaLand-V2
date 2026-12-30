# Autoregressive control panel

This exploratory analysis was designed after seeing S34. Each comparison holds the autoregressive decoder family, seed 42, 512 updates and 268,435,456 training positions fixed. S30 uses a loop and S29 uses the single lexical stack. Compare both against dense S34, window S35, linear S36, sparse S37 and hybrid S38. Each later control also compares directly with S34. These contrasts cover whole architectures at one seed. Training costs vary. They cannot isolate a loop effect or establish a long-context claim beyond the 16K development panel.

Register one completed control per new output file. The generator reads S29, S30, S34 and the requested control only. The private reader checks registered requests, checkpoint sidecars, equal training inputs and development aggregates. Controls without routing statistics participate in all five comparisons.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest control_panel.tests.test_panel
python -B -m control_panel --private "$PRIVATE" --control 34 --out "$OUT"
python -B -S -m control_panel.verify "$OUT" --reports results/icml2027/screens --sha256 "$SHA256"
```

The generator prints the aggregate SHA-256 and reads reports from `$PRIVATE/screen/reports` unless given `--reports`. Use the published digest for verification. The standard-library verifier checks matching report bytes, identities, costs, point estimates and interval structure. The optional digest also binds interval values. Recomputing intervals requires the private paired records.

## Reading the comparisons

For `30-34`, differences are S30 minus S34. Each 95% percentile interval uses 10,000 paired bootstrap draws within strata. Intervals describe document sampling variability with no multiplicity adjustment.

| Field | Measurement and resampling unit |
|---|---|
| `long_nll` | 16K causal loss in nats per token on the final 256 tokens of 64 documents in each of four domains |
| `context_benefit` | Difference in 4K minus 16K loss on those same suffixes. Positive favors the left arm’s context gain |
| `linked_nll` | Causal answer loss over 1,999 tokens. Recount tokens in each draw of 32 documents stratified by language and task |
| `exact` | Fraction of 512 linked answers generated exactly. Keep all 16 queries per document together |
| `probe_net` | Intact minus evidence-removed exact fraction on 40 single-key documents stratified by language |

The profile ratio divides left by right training positions per second on updates 21–120. Scheduler GPU-hours cover each full screen attempt. The table of runs records both costs and the contrasts give the GPU-hour difference. Neither cost receives a document interval.
