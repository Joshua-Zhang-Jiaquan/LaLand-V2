# Closed optimizer work and campaign charges

**584.0483 of 500 H100-hours** qualify from completed allocations. Another 98.5611 saved optimizer hours came from interrupted attempts and are excluded from that floor. Open attempts receive zero credit here. The floor by itself cannot establish effectiveness.

| Reader | Last eligible step | Credited hours | Excluded saved hours | Open through step | Reserved hours |
|---|---:|---:|---:|---:|---:|
| F1 | [11,650](../boundary_snapshot/evidence/F1-11650.json) | 148.7323 | 24.0397 | 11,770 | 68.0000 |
| F2 | [11,650](../boundary_snapshot/evidence/F2-11650.json) | 150.7210 | 24.5054 | 11,770 | 68.0000 |
| H1 | [11,650](../boundary_snapshot/evidence/H1-11650.json) | 152.1470 | 24.8888 | 11,770 | 68.0000 |
| H2 | [11,514](../boundary_snapshot/evidence/H2-11514.json) | 132.4481 | 25.1271 | 11,650 | 37.8667 |

These steps only include eligible time after closure. A reader can have a newer checkpoint in the [training inventory](../restart_audit/CONTINUATION.md).

## Phase accounting before QR7 transfer reservations

| Phase | Charged | Full open reservations | Limit | Room after reservations |
|---|---:|---:|---:|---:|
| diagnose | 44.7978 | 0.0000 | 500 | 455.2022 |
| screen | 572.8267 | 0.0000 | 900 | 327.1733 |
| finalist | 364.2911 | 37.8667 | 500 | 97.8422 |
| confirmation | 0.0000 | 0.0000 | 2,400 | 2400.0000 |
| transfer | 0.0000 | 0.0000 | 1,600 | 1600.0000 |
| evaluate | 9.0178 | 0.0000 | 900 | 890.9822 |
| reserve | 0.0000 | 204.0000 | 700 | 496.0000 |
| **Campaign** | **990.9333** | **241.8667** | **7,500** | **6267.2000** |

Charges include the [six closed diagnostics](../commitment_review/README.md) and time spent on evaluation and failed work. Open requests reserve their full duration. This cut excludes the four QR7 transfer holds. See the [combined account](../qr7_account/TABLES.md) for remaining room. The [evidence](evidence.json) records the attempt cutoffs for this snapshot.

Private reconstruction arguments are `--cutoffs 9+ 9+ 9+ 8+`.
