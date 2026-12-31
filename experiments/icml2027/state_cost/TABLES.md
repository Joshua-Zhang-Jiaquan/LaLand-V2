# Conditional capacity after cycle four

This projection starts at step 11,002. Completed qualifications at 131K cost 41.040 H100-hours across all four readers. At that point the round had earned 317.497 optimizer H100-hours. Later reservations and charges are outside this historical snapshot.

## Current round

These [scenarios](../width_forecast/README.md) extrapolate the measured 131K training rates. Each assumes all subsequent optimizer updates succeed. A conflict in a scenario means the downstream values are hypothetical.

| Scenario | Projected eligible hours | Finalist room after 262K | Reserve room after 524K | Conflicts |
|---|---:|---:|---:|---|
| optimizer_only | 768.22 | 123.47 | 537.03 | None projected |
| with_replay | 768.22 | 118.88 | 529.13 | None projected |
| with_evaluations | 768.22 | 90.88 | 501.13 | None projected |
| illustrative | 768.22 | 76.50 | 492.99 | None projected |
| slower_later | 900.64 | 32.73 | 392.29 | duration_11770 |
| higher_overhead | 768.22 | 21.32 | 449.75 | duration_11778 |

## What four fresh 10B students would require

Rates in positions/s per eight-card worker, rounded up. Minimum rates assume zero other charges. The last two columns also require enough room to reserve a 262K qualification after all four 131K stages finish. They ignore all earlier 262K charges. Even this optimistic calculation can rule out a schedule.

| Current scenario | 16K and 65K | 131K and 262K | 524K | 131K before last 262K admission | 131K before four simultaneous 262K requests |
|---|---:|---:|---:|---:|---:|
| optimizer_only | 184,171 | 154,606 | 17,773 | 114,486 | No room |
| with_replay | 184,171 | 160,566 | 18,038 | 121,146 | No room |
| with_evaluations | 184,171 | 210,034 | 19,046 | 187,941 | No room |
| illustrative | 184,171 | 249,538 | 19,361 | 262,234 | No room |
| slower_later | 184,171 | 583,234 | 24,330 | No room | No room |
| higher_overhead | 184,171 | 895,292 | 21,222 | No room | No room |

[Assumptions and decision limits](README.md) · [Checked inputs](estimate.json) · [Latest actual accounting](../stage_account/TABLES.md)
