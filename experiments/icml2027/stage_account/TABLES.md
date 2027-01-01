# Closed optimizer work and campaign charges

**770.9687 of 500 H100-hours** qualify from completed allocations. Another 98.5611 saved optimizer hours came from interrupted attempts and are excluded from that floor. Open attempts receive zero credit here. The floor by itself cannot establish effectiveness.

| Reader | Last eligible step | Credited hours | Excluded saved hours | Open through step | Reserved hours |
|---|---:|---:|---:|---:|---:|
| F1 | [11,778](../boundary_snapshot/evidence/F1-11778.json) | 188.7622 | 24.0397 | — | 0.0000 |
| F2 | [11,778](../boundary_snapshot/evidence/F2-11778.json) | 191.3731 | 24.5054 | — | 0.0000 |
| H1 | [11,778](../boundary_snapshot/evidence/H1-11778.json) | 193.3483 | 24.8888 | — | 0.0000 |
| H2 | [11,778](../boundary_snapshot/evidence/H2-11778.json) | 197.4850 | 25.1271 | — | 0.0000 |

These steps only include eligible time after closure. A reader can have a newer checkpoint in the [training inventory](../restart_audit/CONTINUATION.md).

## Phase accounting before QR7 transfer reservations

| Phase | Charged | Full open reservations | Limit | Room after reservations |
|---|---:|---:|---:|---:|
| diagnose | 44.7978 | 0.0000 | 500 | 455.2022 |
| screen | 572.8267 | 0.0000 | 900 | 327.1733 |
| finalist | 387.3511 | 0.0000 | 500 | 112.6489 |
| confirmation | 0.0000 | 0.0000 | 2,400 | 2400.0000 |
| transfer | 0.0000 | 0.0000 | 1,600 | 1600.0000 |
| evaluate | 9.0178 | 0.0000 | 900 | 890.9822 |
| reserve | 176.9044 | 0.0000 | 700 | 523.0956 |
| **Campaign** | **1190.8978** | **0.0000** | **7,500** | **6309.1022** |

Charges include the [six closed diagnostics](../commitment_review/README.md) and time spent on evaluation and failed work. Open requests reserve their full duration. This cut excludes the four QR7 transfer holds. See the [combined account](../qr7_account/TABLES.md) for remaining room. The [evidence](evidence.json) records the attempt cutoffs for this snapshot.

Private reconstruction arguments are `--cutoffs 11 11 11 11`.
