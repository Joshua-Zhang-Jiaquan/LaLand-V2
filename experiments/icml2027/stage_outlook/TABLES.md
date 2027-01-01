# What could constrain the last two widths?

Closed allocations contribute 562.29 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Reader requests commit 32 of their original 32 cards at these cutoffs. All costs are H100-hours.

The [combined account](../qr7_account/TABLES.md) carries 32 separately authorized QR7 cards in transfer at the 2027-01-01 01:29:07 UTC external cutoff. Unresolved bookings reduce campaign room throughout the projection. They contribute no reader occupancy or optimizer credit.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,650 | Full tail | 60,024 | 11,770 | 510 |
| F2 | 11,650 | Full tail | 58,862 | 11,770 | 510 |
| H1 | 11,514 | 100 after warmup | 57,657 | 11,650 | 285 |
| H2 | 11,514 | 100 after warmup | 57,834 | 11,650 | 284 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 341.56 | 75.87 | 82.57 |
| reserve | 0.00 | 136.00 | 564.00 |
| transfer | 0.00 | 1530.67 | 69.33 |
| campaign | 968.20 | 1742.53 | 4789.26 |

## If every remaining interval closes cleanly

Modeled charges include earlier bills and one estimate for each remaining reader interval. Campaign exposure adds the outstanding transfer reservations. A timeout makes completion hypothetical. Rate floors give the common positions/s required per worker to fit the phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 105.43 | 493.03 | 1228.18 | 2758.85 | 4741.15 | 769.12 | 17,738 | 15,601 |
| slower_later | 105.43 | 448.29 | 1272.93 | 2803.59 | 4696.41 | 809.85 | 17,738 | 15,601 |
| higher_overhead | 95.04 | 449.80 | 1281.80 | 2812.47 | 4687.53 | 769.12 | 20,201 | 17,732 |

## Modeled event order

Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 417.43 | 272.00 | 2823.88 | 26.3 | 9.87 | 11.82 | already | complete |
| illustrative | barrier | 417.43 | 272.00 | 2823.88 | 26.3 | 9.87 | 11.82 | already | complete |
| slower_later | independent | 417.43 | 272.00 | 2823.88 | 27.0 | 11.30 | 11.82 | already | complete |
| slower_later | barrier | 417.43 | 272.00 | 2823.88 | 27.0 | 11.30 | 11.82 | already | complete |
| higher_overhead | independent | 417.43 | 272.00 | 2834.27 | 32.0 | 7.54 | 12.47 | already | duration shortfall F1 11,778 |
| higher_overhead | barrier | 417.43 | 272.00 | 2834.27 | 26.3 | 11.73 | 12.47 | already | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for budget room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,650 | 2 | 0 | 0 | 284–285 | +85.5 | 38,857 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +169.8 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.3 | 32,312 |
| slower_later | 11,650 | 2 | 0 | 0 | 284–285 | +85.5 | 38,857 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | +90.9 | 37,494 |
| slower_later | 11,778 | 4 | 0 | 0 | 79–81 | +20.7 | 28,510 |
| higher_overhead | 11,650 | 2 | 0 | 0 | 284–285 | +46.5 | 46,525 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +117.2 | 43,032 |
| higher_overhead | 11,778 | 2 | 0 | 0 | 73 | -8.6 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `5ce72bd476714725e30a6f67a70d53c98ab6a2c5fca101f12bcb4bcd62a1f4a5`
