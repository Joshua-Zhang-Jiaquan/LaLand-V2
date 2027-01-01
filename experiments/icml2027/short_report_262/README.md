# Audit the 4K neural reader with a 262K index

## Step 11,650

The [paired results](TABLES.md) compare ten paths on 10,240 predictions. The 4K neural reader with a 262K index beat the native 262K reader on all 20 reciprocal pairs. Relative to the same 4K reader with a local index, just three pairs improved. Removing those three reverses the mean difference. The joint test and both requirements for distant evidence remain unmet. This finding motivates separate controls for [risk on a contiguous span](../mass_floor/DEVELOPMENT.md) and [a run of consecutive copies](../copy_path/EXPLORATORY.md).

Use the [registered protocol](../short_reader_262/DESIGN.md) and the existing [capture and replay instructions](../short_reader_262/README.md). This package accepts a case-free aggregate for cycle-four F2 at step 11,650. It reads only the specified JSON and public files in this checkout. Supply the SHA-256 of the aggregate bytes from a separate witness. The private archive receipt identifies a different object.

From `experiments/icml2027`, use the following command for the final table. It prints Markdown to stdout only after the checks pass. Save the output beside this README for working relative links.

~~~sh
python -BS -m short_report_262 "$AGGREGATE" --sha256 "$WITNESS" --publication
~~~

The F2 boundary and decision receipts are mandatory, including the 131K probe. For an internal check before the four-reader [window comparison](../window_gain/README.md) arrives, omit `--publication`. A missing comparison then produces a visibly interim report. An existing comparison always has to pass.

## What the public evidence can establish

- The checker requires the exact study identity, panel size, slot and language coverage, mutation count, source commitments, previous checkpoint and successful training gates. It reuses the public [boundary](../boundary_snapshot/report.py) and [gate](../gate_margins/table.py) checks. The original reader identity comes from the [historical snapshot](../historical_reader/README.md).
- The four-reader record adds both constructed GPU means, the F2 training evidence digest and the constructed panel identity. Together with the earlier 131K panel, these reconstruct the neural input commitment. The ordinary development loss in a boundary receipt measures a different population.
- For each of ten paths and five signed contrasts, English and Chinese receive equal weight. The combined mean equals one block-start mean plus 31 later means, divided by 32. The same identity holds within language. A posterior starting at even odds cannot lose more than log(2) nats to its neural base over a 256-target episode.
- The checker rebuilds each gain, the bands from their common radius, both decision bits, the count sums and the CPU minus GPU identities. It checks sign and median feasibility and bounds the discarded positive mass implied by the clipped mean. Contrasts that change more pairs than available changed target sites fail. A change in normalized token mass can leave the target probability unchanged.
- The [membership counts](../donor_65/coverage.json) rule out a single packed member spanning the remote gap. Interpret a distance effect as evidence of a useful sparse continuation on these histories. It cannot establish long-document reasoning, hardware speed, or eligibility for selection.

A public aggregate cannot reproduce individual signs, the identity of discarded pairs, the exact bootstrap estimates, mutation outputs or raw document, anchor and archive digests. Those require the witnessed private replay. The public check tests necessary consistency conditions and authenticates the supplied bytes. It cannot replace independent measurements.

The renderer uses only the Python standard library. The generated tests use NumPy and the existing score aggregator.

~~~sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s short_report_262/tests -v
~~~
