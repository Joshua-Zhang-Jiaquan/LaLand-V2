# Can already admitted training records supply longer contiguous windows?

31 December 2026. The [continuity audit](../continuity/README.md) found only two ordinary members with 262,144 earlier positions in the 524K stage. The [packer](../../hl-block200/build.py) takes the beginning of each record and discards any remainder when the row fills. Before inspecting parent lengths, ask how much contiguous material disappears through this truncation.

## Scope

Read only training metadata. Use the 110 authenticated releases after the initial screen, including the 15,936 adjustment. Exclude the screen, development, confirmation, test, evaluation packs and every linked or synthetic row. Inspect only plain rows. Use the selected training record identifiers to join against the staged input index. Require its original SHA-256 and row groups satisfying the same training-only source, file and split conditions as the packer. Only offset and length columns are needed. Read no underlying token arrays, decoded texts, continuation labels or document-level scores. Publish aggregate counts. Do not write into the data store.

## Counts and interpretation

For each ordinary training member compare positions taken in its row, source length and discarded tail length. Group by training width and separately by language or subject. Require complete tasks and position totals for every release, unique selected records, exact offsets, one source per matching group, and no internal truncation. A non-final member must have been used in full. Check the available training index even for those members if feasible.

Count members, nonoverlapping complete windows, and source capacity for 65,536, 131,072, 262,144 and 524,288 positions in each of three views. The third view counts only unused tails of already admitted records. Separately count full 256-target spans with strictly more than 262,144 earlier positions in the same contiguous view. Compare against the exact original continuity totals wherever the populations agree. Count every source only once. Do not extrapolate to the full corpus or treat overlapping row lengths as independent data.

These are upper bounds. Repacking would require disjointness and contamination checks, content inspection within authorized training data, source balancing and a new frozen training release. Any additional tail would belong to its original training family. Such inputs cannot become independent evaluation cases. The current four runs and their ordering must remain untouched.
