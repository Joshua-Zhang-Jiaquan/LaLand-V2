# What could constrain the last two widths?

Closed allocations contribute 770.97 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Reader requests commit 0 of their original 32 cards at these cutoffs. All costs are H100-hours.

The [combined account](../qr7_account/TABLES.md) carries 32 separately authorized QR7 cards in transfer at the 2027-01-01 01:29:07 UTC external cutoff. Unresolved bookings reduce campaign room throughout the projection. They contribute no reader occupancy or optimizer credit.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,778 | Full tail | 59,590 | — | — |
| F2 | 11,778 | Full tail | 59,087 | — | — |
| H1 | 11,778 | Full tail | 57,674 | — | — |
| H2 | 11,778 | Full tail | 57,057 | — | — |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 387.35 | 0.00 | 112.65 |
| reserve | 176.90 | 0.00 | 523.10 |
| transfer | 0.00 | 1530.67 | 69.33 |
| campaign | 1190.90 | 1530.67 | 4778.44 |

## If every remaining interval closes cleanly

Modeled charges include earlier bills and one estimate for each remaining reader interval. Campaign exposure adds the outstanding transfer reservations. A timeout makes completion hypothetical. Rate floors give the common positions/s required per worker to fit the phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Campaign charges | Campaign exposure | Campaign left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 112.65 | 523.10 | 1190.90 | 2721.56 | 4778.44 | 770.97 | — | — |
| slower_later | 112.65 | 523.10 | 1190.90 | 2721.56 | 4778.44 | 770.97 | — | — |
| higher_overhead | 112.65 | 523.10 | 1190.90 | 2721.56 | 4778.44 | 770.97 | — | — |

## Modeled event order

Each peak includes full bookings and prior charges. Mean cards is the time-weighted count of reader cards through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Peak campaign | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 387.35 | 176.90 | 2721.56 | — | 0.00 | 0.00 | already | complete |
| illustrative | barrier | 387.35 | 176.90 | 2721.56 | — | 0.00 | 0.00 | already | complete |
| slower_later | independent | 387.35 | 176.90 | 2721.56 | — | 0.00 | 0.00 | already | complete |
| slower_later | barrier | 387.35 | 176.90 | 2721.56 | — | 0.00 | 0.00 | already | complete |
| higher_overhead | independent | 387.35 | 176.90 | 2721.56 | — | 0.00 | 0.00 | already | complete |
| higher_overhead | barrier | 387.35 | 176.90 | 2721.56 | — | 0.00 | 0.00 | already | complete |

## Independent order by stop

No reader intervals remain. Any unresolved transfer bookings stay reserved.

[Assumptions and reproduction](README.md) · Public cut `75334f7351d999a1284cea2739964eec0c2034dacc6810011de6f17cd1b05399`
