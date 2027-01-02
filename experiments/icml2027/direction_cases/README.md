# Distant linear evidence at the pre-exposure boundary

[Prospective design](DESIGN.md) · [Two training sources](../source_262/README.md) · [Numerical decomposition](../opening_direction/README.md)

Every window uses a 266,240-position input. The exact pages are the earlier
short reader’s ordered choices shifted by 256 pages. The immediately preceding
page stays visible too. The R, I and D paths replay the full writer at the same
absolute positions, checking every recent key and value. Reset discards
the first chunk’s accumulators before further writes and subtracts its
count, including the 256-token common buffer. Only the first 3,840 IDs differ
between I and D. The target projection sees 248,070 active IDs.

The fixed two-query reader uses positivity in its background reads. Decoder
normalization uses the magnitude of the corrected count. The projection
receives the unmodified hidden states, with no probability from the pointer.
When native addresses match, the pointer-off cross entropy must reproduce
the earlier private row. No earlier mean is substituted into a comparison.

## Reproduction

Run with the same offline CPU environment and source receipts as the
[previous capture](../source_262/README.md). Keep the original archive
read-only. The output folder must be a fresh absolute path under a private
parent directory outside any checkout and input tree. Preserve each emitted
receipt independently. Each of eight windows is durable and the private
record contains the per-position terms. Keep these files private.

~~~bash
python -B -m unittest discover -s opening_direction/tests -q
python -B -c 'from historical_reader import launch; launch(["-m","unittest","discover","-s","direction_cases/tests","-v"])'

run_direction_cases() {
  python -B -c 'from historical_reader import launch; import sys; launch(["-m","direction_cases.run",*sys.argv[1:]])' \
    --root "$ROOT" --pilot "$PILOT" --parent "$F2_11650" --private "$PRIVATE" "$@"
}

run_direction_cases > "$REPORT"
run_direction_cases --receipt "$COMPLETE" --replay > "$REPLAY"
cmp "$REPORT" "$REPLAY"
python -BS -m direction_cases.table "$REPORT" --sha256 "$SHA256"
~~~

An interrupted capture resumes with `--receipt` and its most recent independently
verified prefix digest. A complete replay checks the original bound checkpoint
and both archives without invoking the model. It reconstructs the aggregate
from the private values. The public verifier checks the commitments, internal
arithmetic, counts and claim scope. It cannot recover private predictions.
Only the aggregate and protocol are suitable for publication.

## Limits

The two sources belong to different domains and each contributes four heavily
overlapping histories. Their own packets are scheduled after the checkpoint.
Related material elsewhere in training cannot be excluded. Positive slopes
on conditional vocabulary distributions describe a local direction. They
cannot support a general claim of long-context reasoning or select a model.
