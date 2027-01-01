# What could constrain the last two widths?

Closed allocations contribute 540.75 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Reader requests commit 32 of their original 32 cards at these cutoffs. All costs are H100-hours.

The [combined account](../qr7_account/TABLES.md) carries 32 separately authorized QR7 cards in transfer at the 2027-01-01 01:29:07 UTC external cutoff. Unresolved bookings reduce campaign room throughout the projection. They contribute no reader occupancy or optimizer credit.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,650 | Full tail | 60,024 | 11,770 | 510 |
| F2 | 11,514 | 100 after warmup | 58,788 | 11,650 | 280 |
| H1 | 11,514 | 100 after warmup | 57,657 | 11,650 | 285 |
| H2 | 11,514 | 100 after warmup | 57,834 | 11,650 | 284 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 319.23 | 113.20 | 67.57 |
| reserve | 0.00 | 68.00 | 632.00 |
| transfer | 0.00 | 1530.67 | 69.33 |
| campaign | 945.87 | 1711.87 | 4842.26 |

## If every remaining interval closes cleanly

Modeled charges include earlier bills and one estimate for each remaining reader interval. Campaign exposure adds the outstanding transfer reservations. A timeout makes completion hypothetical. Rate floors give the common positions/s required per worker to fit the phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 101.67 | 492.97 | 1232.00 | 2762.67 | 4737.33 | 769.20 | 23,627 | 15,601 |
| slower_later | 101.67 | 448.22 | 1276.76 | 2807.42 | 4692.58 | 809.95 | 23,627 | 15,601 |
| higher_overhead | 86.12 | 449.74 | 1290.78 | 2821.45 | 4678.55 | 769.20 | 27,279 | 17,732 |

## Modeled event order

Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 432.43 | 272.00 | 2827.64 | 29.0 | 9.87 | 11.82 | already | complete |
| illustrative | barrier | 432.43 | 272.00 | 2827.64 | 29.0 | 9.87 | 11.82 | already | complete |
| slower_later | independent | 432.43 | 272.00 | 2827.64 | 29.3 | 11.30 | 11.82 | already | complete |
| slower_later | barrier | 432.43 | 272.00 | 2827.64 | 29.3 | 11.30 | 11.82 | already | complete |
| higher_overhead | independent | 432.43 | 272.00 | 2843.19 | 32.0 | 7.54 | 12.47 | already | duration shortfall F1 11,778 |
| higher_overhead | barrier | 432.43 | 272.00 | 2843.19 | 29.0 | 11.73 | 12.47 | already | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for budget room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,650 | 3 | 0 | 0 | 280–285 | +84.3 | 39,463 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +169.8 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.3 | 32,312 |
| slower_later | 11,650 | 3 | 0 | 0 | 280–285 | +84.3 | 39,463 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | +90.9 | 37,494 |
| slower_later | 11,778 | 4 | 0 | 0 | 79–81 | +20.7 | 28,510 |
| higher_overhead | 11,650 | 3 | 0 | 0 | 280–285 | +45.6 | 47,320 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +117.2 | 43,032 |
| higher_overhead | 11,778 | 1 | 0 | 0 | 73 | -8.1 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `c6bd0e8cc3792644e6c7b38763b1de01f8a30869a799ed117783c54f5f21e243`
