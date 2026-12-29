# Paired architecture contrasts

This is exploratory analysis of the fixed development screens at seed 42. The H/L interaction analysis was specified after seeing S26. The eight-cell version was specified while S27 and S28 were training. The results cannot select a model for confirmation. The factorial uses the existing [screen contracts](../analysis_dev/screens.py) and [trajectory audit](../analysis_dev/trajectory.py).

| Stack | Masked without loop | Masked with loop | AR without loop | AR with loop |
|---|---|---|---|---|
| H/L | 17 | 21 | 25 | 26 |
| Flat | 27 | 28 | 29 | 30 |

The state loop performs two deterministic, tied local updates over a single lexical read. The token decoder and the state loop are separate factors. Every positive factor moves from the first level to the second, in the order H/L to flat, masked to autoregressive, and no loop to loop. A main effect averages the differences over the other factors. For the interaction of two factors, take the difference of differences and average over the remaining factor. The three-way term is the flat interaction minus the H/L interaction. Each simple contrast names its first and second screen explicitly. The output records all linear coefficients.

For language, lower NLL is better and a positive short-minus-long effect favors longer context. For exact and net fractions, higher is better. Use the same 256 natural documents and 256 scored suffix tokens, clustered by document within each of four domains. For linked tasks, keep the 16 answers per document together within each of eight language-by-task groups. All 512 answers count equally for exact recovery. The 1,999 tokens weight causal loss, including the denominator in every draw. Single-key net is intact minus removed accuracy on 20 examples per language.

Each contrast uses 10,000 stratified paired draws with common indices across all cells. The 4K and 16K scores share indices. Intervals are marginal 95% percentiles for document uncertainty at one training seed. Do not use them as simultaneous intervals or tests of training-seed variation. The first clock alarm is the earliest recorded price crossing for each model at one trainer H100-hour. Different positions and clock overshoot limit its interpretation. Equal updates also need separate accounting of matrix work and latency.

## Reproduction

Use an unused output path. The private reader takes no case selection options. It verifies the fixed development anchor, iteration history, receipts and first clock payload. Use `--design full` only when all eight screens are ready.

```sh
python -m factorial_dev --private "$PRIVATE" --design hierarchy --out "$NEW_JSON"
python -m factorial_dev.verify results/icml2027/screens/factorial-hl.json
```

The public verifier checks every simple difference and its interval against paired trajectories. It reconstructs each main effect and interaction point estimate from the connected comparison graph. It cannot reconstruct a joint bootstrap interval from marginal intervals. That requires the private reader. For the eight-cell design add `--full` to the verifier. The public output contains no raw answers, document identifiers or checkpoint paths.
