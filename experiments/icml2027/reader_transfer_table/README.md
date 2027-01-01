# Audit the 131K query-count comparison

Use the [registered design](../reader_transfer_131/DESIGN.md) and the [paired report](../reader_transfer_131/report.py) generated after all six new archives and both F2 archives pass replay. From `experiments/icml2027`, supply a separately witnessed SHA-256 of the aggregate bytes.

~~~sh
python -BS -m reader_transfer_table "$AGGREGATE" --sha256 "$WITNESS"
python -BS -m unittest discover -s reader_transfer_table/tests -v
~~~

The command prints Markdown after verification. Append `--details` to include every combination of checkpoint or paired change, pointer, family, effect and slot with domain means, confidence intervals and pair counts. Save that output in this directory for working relative links. It needs only the standard library and the public checkout. The tests use generated values.

In detailed rows, `live` and `off` indicate pointer state. The `trained` contrast is the sum of the remaining one-query gap (`shared_one`) and the contribution of activating the second query (`inference`). The sign counts for native NLL levels simply describe losses above the tie threshold.

The first table keeps the five conditions in registration order for each family. The flat comparison is primary. The hierarchical comparison has its own five conditions. Only the all-position, pointer-enabled estimates at 11,394 enter these checks. The earlier weights, paired change, pointer-off scores and separate block positions help interpret a result. A better intact loss alone cannot establish better use of the extra history.

The verifier checks the [reader commitments](../fixed_131/evidence/step-11394.json), the [original F2 estimates](../source_131/README.md), all 1,170 summary rows, signed decompositions, slot and language weights, eligibility flag and unrounded criteria. The paired change uses later minus earlier estimates. Its interval comes from resampling the paired changes together. Public summaries cannot reconstruct individual predictions, new archive receipts, tokenwise attribution or the original bootstrap draws. These remain checks for private replay. This study has one seed and only three English pairs. Neither language generalization nor a deployment cost comparison follows from these tables.
