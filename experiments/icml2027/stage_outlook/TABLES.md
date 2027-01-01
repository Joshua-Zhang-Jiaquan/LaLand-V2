# What could constrain the last two widths?

Closed allocations contribute 584.05 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Reader requests commit 32 of their original 32 cards at these cutoffs. All costs are H100-hours.

The [combined account](../qr7_account/TABLES.md) carries 32 separately authorized QR7 cards in transfer at the 2027-01-01 01:29:07 UTC external cutoff. Unresolved bookings reduce campaign room throughout the projection. They contribute no reader occupancy or optimizer credit.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,650 | Full tail | 60,024 | 11,770 | 510 |
| F2 | 11,650 | Full tail | 58,862 | 11,770 | 510 |
| H1 | 11,650 | Full tail | 58,250 | 11,770 | 510 |
| H2 | 11,514 | 100 after warmup | 57,834 | 11,650 | 284 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 364.29 | 37.87 | 97.84 |
| reserve | 0.00 | 204.00 | 496.00 |
| transfer | 0.00 | 1530.67 | 69.33 |
| campaign | 990.93 | 1772.53 | 4736.53 |

## If every remaining interval closes cleanly

Modeled charges include earlier bills and one estimate for each remaining reader interval. Campaign exposure adds the outstanding transfer reservations. A timeout makes completion hypothetical. Rate floors give the common positions/s required per worker to fit the phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 109.24 | 493.49 | 1223.91 | 2754.58 | 4745.42 | 768.48 | 10,180 | 15,601 |
| slower_later | 109.24 | 448.87 | 1268.54 | 2799.20 | 4700.80 | 809.10 | 10,180 | 15,601 |
| higher_overhead | 104.05 | 450.31 | 1272.29 | 2802.95 | 4697.05 | 768.48 | 11,394 | 17,732 |

## Modeled event order

Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 402.16 | 272.00 | 2820.07 | 23.7 | 9.85 | 11.81 | already | complete |
| illustrative | barrier | 402.16 | 272.00 | 2820.07 | 23.7 | 9.85 | 11.81 | already | complete |
| slower_later | independent | 402.16 | 272.00 | 2820.07 | 24.6 | 11.26 | 11.81 | already | complete |
| slower_later | barrier | 402.16 | 272.00 | 2820.07 | 24.6 | 11.26 | 11.81 | already | complete |
| higher_overhead | independent | 402.16 | 272.00 | 2825.26 | 32.0 | 7.54 | 12.46 | already | duration shortfall F1 11,778 |
| higher_overhead | barrier | 402.16 | 272.00 | 2825.26 | 23.6 | 11.70 | 12.46 | already | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for budget room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,650 | 1 | 0 | 0 | 284 | +85.5 | 38,857 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +170.7 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.0 | 32,312 |
| slower_later | 11,650 | 1 | 0 | 0 | 284 | +85.5 | 38,857 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | +92.1 | 37,494 |
| slower_later | 11,778 | 4 | 0 | 0 | 79–81 | +20.7 | 28,510 |
| higher_overhead | 11,650 | 1 | 0 | 0 | 284 | +46.5 | 46,525 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +118.2 | 43,032 |
| higher_overhead | 11,778 | 3 | 0 | 0 | 73 | -8.9 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `1f95c6a87fdcb62fb766068a3827401355627faaf1ed607d177d9146f6a82acf`
