# What could constrain the last two widths?

Closed allocations contribute 605.96 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Reader requests commit 32 of their original 32 cards at these cutoffs. All costs are H100-hours.

The [combined account](../qr7_account/TABLES.md) carries 32 separately authorized QR7 cards in transfer at the 2027-01-01 01:29:07 UTC external cutoff. Unresolved bookings reduce campaign room throughout the projection. They contribute no reader occupancy or optimizer credit.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,650 | Full tail | 60,024 | 11,770 | 510 |
| F2 | 11,650 | Full tail | 58,862 | 11,770 | 510 |
| H1 | 11,650 | Full tail | 58,250 | 11,770 | 510 |
| H2 | 11,650 | Full tail | 57,844 | 11,770 | 510 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 387.35 | 0.00 | 112.65 |
| reserve | 0.00 | 272.00 | 428.00 |
| transfer | 0.00 | 1530.67 | 69.33 |
| campaign | 1013.99 | 1802.67 | 4683.34 |

## If every remaining interval closes cleanly

Modeled charges include earlier bills and one estimate for each remaining reader interval. Campaign exposure adds the outstanding transfer reservations. A timeout makes completion hypothetical. Rate floors give the common positions/s required per worker to fit the phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 112.65 | 493.50 | 1220.49 | 2751.16 | 4748.84 | 768.47 | — | 15,601 |
| slower_later | 112.65 | 448.88 | 1265.12 | 2795.78 | 4704.22 | 809.09 | — | 15,601 |
| higher_overhead | 112.65 | 450.32 | 1263.68 | 2794.34 | 4705.66 | 768.47 | — | 17,732 |

## Modeled event order

Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 387.35 | 272.00 | 2816.66 | 31.6 | 6.54 | 8.50 | already | complete |
| illustrative | barrier | 387.35 | 272.00 | 2816.66 | 31.6 | 6.54 | 8.50 | already | complete |
| slower_later | independent | 387.35 | 272.00 | 2816.66 | 31.6 | 7.95 | 8.50 | already | complete |
| slower_later | barrier | 387.35 | 272.00 | 2816.66 | 31.6 | 7.95 | 8.50 | already | complete |
| higher_overhead | independent | 387.35 | 272.00 | 2816.66 | 32.0 | 7.54 | 8.50 | already | duration shortfall F1 11,778 |
| higher_overhead | barrier | 387.35 | 272.00 | 2816.66 | 31.6 | 7.74 | 8.50 | already | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for budget room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +170.8 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.0 | 32,312 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | +92.1 | 37,494 |
| slower_later | 11,778 | 4 | 0 | 0 | 79–81 | +20.7 | 28,510 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +118.3 | 43,032 |
| higher_overhead | 11,778 | 4 | 0 | 0 | 73–74 | -8.9 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `e07ec5e859ed449a23e7e1cacf2f8bce375d4f5c8e6c4eb03e49084c95e465f8`
