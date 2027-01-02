# Verifying paired comparisons after archive compression

[Fixed contrasts and criteria](../archive_read/DESIGN.md) · [Reader](../archive_read/README.md) · [Retained bytes and work](../archive_work/BUDGET.md)

Use `archive_report.summarize(loss, hit, membership)` on the exact path set in `PATHS`. Each loss array is FP64 and each correctness array is Boolean. All arrays have shape 64 × 256. After scoring, derive uint8 occurrence categories with `history_profile.bucket` on the corresponding accepted 16K history. Use 0 for an occurrence inside the crop, 1 for a boundary crossing at most 4,096 positions back, 2 for an earlier occurrence more than 4,096 positions back, and 3 for a word absent from the observed history.

The complete family shares 20,000 domain-stratified document resamples across 20 contrasts. `validate(summary)` reconciles the published aggregate counts, gains and decisions. `render(summary)` emits Markdown with the 20 effects, four domains and occurrence slices. Each subset's contribution to the overall gain divides by the entire panel size. The corresponding within-group number uses only its own token count.

The five checks concern two loss tolerances and three improvement comparisons. Neither byte counts nor correction magnitudes establish latency. Repeated development evidence alone cannot confirm a model or support a claim about a longer context window.
