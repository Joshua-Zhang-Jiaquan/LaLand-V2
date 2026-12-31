# Continuous history in the scheduled long stages

[Vector figure](source-lengths.svg) · [Counts and denominators](source-lengths.csv)

![Intact scheduled rows, possible assignments from selected records and the size ceiling in 540 training groups](source-lengths.svg)

**Figure.** None of the 1,536 ordinary rows scheduled at 524,288 tokens comes
from a single record. In that stage only 68,056 of 805,306,368 ordinary prediction
targets have **more than 262,144** preceding tokens in the same record. Two
members in two rows supply all 264 nonoverlapping spans of 256 such targets.
Their histories overlap. No ordinary row ends with a qualifying 256-token span.

The [continuity audit](../continuity/README.md) counts 68,058 targets at the
inclusive threshold. A member is one contiguous slice of a source record.
A member of length L contributes max(0, L − 262,144) targets at the inclusive
threshold and max(0, L − 262,145) above it. The two eligible members account
for the two-target difference.

## Reading the columns

- **Scheduled rows** count ordinary slots at the indicated stage. An intact
  row uses a single member. The CSV also counts complete windows inside packed
  members across all stages. For example, both packed 262,144-token windows
  occur in wider rows. Zero rows in the 262,144 stage are intact.
- **Selected source records** use the full lengths of ordinary training
  records before packing. At each width, a record counts once if long enough
  and can contribute several disjoint complete windows. Counts at different
  widths overlap. **A** repacks these selected records. At 262,144 tokens,
  114 windows come from 108 records. Reserving four records for the wider
  stage leaves at most 104 filled slots.
- **540 groups by length** counts all records at least as long as the width
  within the original 1,024 to 1,048,576 size limits. Other records exclude
  the selected set. **B** uses only these other records. Their lengths give
  ceilings before checks for duplicate content, exclusions and prior use.
- Each scenario fills wider stages first, preserves ordinary row counts within
  domain and uses each record at most once across stages. A and B compete for
  the same slots. The CSV includes a third alternative using discarded
  suffixes alone. Its 524K ceiling is three rows. Never add the alternatives.

These metadata describe the per-reader schedule in 110 releases after the
initial screen. They exclude synthetic rows, establish no completion status,
and cover only the 540 contributing groups. They cannot establish supply across
all of Nex, coherence within records, or the usefulness of distant text.

For language evidence beyond 262,144 prior tokens, seek diverse intact records
outside this training inventory and hold out entire source families. Compare the
same continuation with long and cropped histories. Count independent sources
and report packed language loss and injected retrieval outcomes separately.

## Reproduction

Run from `experiments/icml2027` with the Python standard library. The first
command verifies both files byte for byte. Only the last command writes them.

```sh
python -BS -m source_figure.render
python -BS -m unittest source_figure.test_figure
python -BS -m source_figure.render --render
```

[The reader](records.py) pins [continuity](../continuity/exposure.json),
[window counts](../parent_lengths/opportunities.json),
[allocation](../parent_lengths/placement.json) and the
[size ceiling](../parent_lengths/supply.json). It rechecks their shared input
commitments and recomputes all three allocations by domain from aggregates.
