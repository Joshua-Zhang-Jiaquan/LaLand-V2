# Closed optimizer work and campaign charges

**307.7431 of 500 H100-hours** qualify from completed allocations. Another 98.5611 saved optimizer hours came from interrupted attempts and are excluded from that floor. Open attempts receive zero credit here. The floor by itself cannot establish effectiveness.

| Reader | Last eligible step | Credited hours | Excluded saved hours | Open through step | Reserved hours |
|---|---:|---:|---:|---:|---:|
| F1 | [11,002](../boundary_snapshot/evidence/F1-11002.json) | 78.3603 | 24.0397 | 11,394 | 50.5333 |
| F2 | [11,002](../boundary_snapshot/evidence/F2-11002.json) | 78.8992 | 24.5054 | 11,394 | 50.9333 |
| H1 | [11,002](../boundary_snapshot/evidence/H1-11002.json) | 79.2858 | 24.8888 | 11,394 | 51.4667 |
| H2 | [10,882](../boundary_snapshot/evidence/H2-10882.json) | 71.1979 | 25.1271 | 11,002 | 24.0000 |

These steps only include eligible time after closure. A reader can have a newer checkpoint in the [training inventory](../restart_audit/CONTINUATION.md).

## Phase accounting

| Phase | Charged | Full open reservations | Limit | Room after reservations |
|---|---:|---:|---:|---:|
| diagnose | 44.6089 | 0.0000 | 500 | 455.3911 |
| screen | 572.8267 | 0.0000 | 900 | 327.1733 |
| finalist | 78.3111 | 176.9333 | 500 | 244.7556 |
| confirmation | 0.0000 | 0.0000 | 2,400 | 2400.0000 |
| transfer | 0.0000 | 0.0000 | 1,600 | 1600.0000 |
| evaluate | 9.0178 | 0.0000 | 900 | 890.9822 |
| reserve | 0.0000 | 0.0000 | 700 | 700.0000 |
| **Campaign** | **704.7644** | **176.9333** | **7,500** | **6618.3022** |

Charges include the [five closed diagnostics](../commitment_review/README.md) and time spent on evaluation and failed work. Open requests reserve their full duration. The aggregate room does not override a phase limit. The [evidence](evidence.json) records the attempt cutoffs for this snapshot.

Private reconstruction arguments are `--cutoffs 6+ 6+ 6+ 5+`.
