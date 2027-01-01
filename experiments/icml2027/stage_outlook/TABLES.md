# What could constrain the last two widths?

Closed allocations contribute 727.85 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Reader requests commit 8 of their original 32 cards at these cutoffs. All costs are H100-hours.

The [combined account](../qr7_account/TABLES.md) carries 32 separately authorized QR7 cards in transfer at the 2027-01-01 01:29:07 UTC external cutoff. Unresolved bookings reduce campaign room throughout the projection. They contribute no reader occupancy or optimizer credit.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,778 | Full tail | 59,590 | — | — |
| F2 | 11,778 | Full tail | 59,087 | — | — |
| H1 | 11,778 | Full tail | 57,674 | — | — |
| H2 | 11,650 | Full tail | 57,844 | 11,770 | 510 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 387.35 | 0.00 | 112.65 |
| reserve | 130.56 | 68.00 | 501.44 |
| transfer | 0.00 | 1530.67 | 69.33 |
| campaign | 1144.56 | 1598.67 | 4756.78 |

## If every remaining interval closes cleanly

Modeled charges include earlier bills and one estimate for each remaining reader interval. Campaign exposure adds the outstanding transfer reservations. A timeout makes completion hypothetical. Rate floors give the common positions/s required per worker to fit the phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 112.65 | 517.12 | 1196.87 | 2727.54 | 4772.46 | 769.10 | — | 4,660 |
| slower_later | 112.65 | 505.80 | 1208.20 | 2738.86 | 4761.14 | 779.41 | — | 4,660 |
| higher_overhead | 112.65 | 506.27 | 1207.73 | 2738.39 | 4761.61 | 769.10 | — | 5,146 |

## Modeled event order

Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 387.35 | 198.56 | 2743.22 | 8.0 | 6.54 | 8.50 | already | complete |
| illustrative | barrier | 387.35 | 198.56 | 2743.22 | 8.0 | 6.54 | 8.50 | already | complete |
| slower_later | independent | 387.35 | 198.56 | 2743.22 | 8.0 | 7.95 | 8.50 | already | complete |
| slower_later | barrier | 387.35 | 198.56 | 2743.22 | 8.0 | 7.95 | 8.50 | already | complete |
| higher_overhead | independent | 387.35 | 198.56 | 2743.22 | 8.0 | 7.76 | 8.50 | already | duration shortfall H2 11,778 |
| higher_overhead | barrier | 387.35 | 198.56 | 2743.22 | 8.0 | 7.76 | 8.50 | already | duration shortfall H2 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for budget room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,770 | 1 | 0 | 0 | 510 | +170.8 | 37,494 |
| illustrative | 11,778 | 1 | 0 | 0 | 74 | +20.9 | 31,609 |
| slower_later | 11,770 | 1 | 0 | 0 | 510 | +92.1 | 37,494 |
| slower_later | 11,778 | 1 | 0 | 0 | 81 | +21.6 | 27,434 |
| higher_overhead | 11,770 | 1 | 0 | 0 | 510 | +118.3 | 43,032 |
| higher_overhead | 11,778 | 1 | 0 | 0 | 74 | -8.1 | 82,414 |

[Assumptions and reproduction](README.md) · Public cut `8ff983dce51672e550f9d03be6002db1237b8043ed391b3d7859fa77eb280a4f`
