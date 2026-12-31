# What could constrain the last two widths?

Closed allocations contribute 500.29 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Open requests commit 32 of 32 cards at these cutoffs. All costs are H100-hours.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,514 | 100 after warmup | 59,591 | 11,650 | 277 |
| F2 | 11,514 | 100 after warmup | 58,788 | 11,650 | 280 |
| H1 | 11,514 | 100 after warmup | 57,657 | 11,650 | 285 |
| H2 | 11,394 | Full tail | 56,810 | 11,514 | 300 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 276.93 | 152.27 | 70.81 |
| reserve | 0.00 | 0.00 | 700.00 |
| campaign | 903.38 | 152.27 | 6444.35 |

## If every remaining interval closes cleanly

Each estimate replaces outstanding bookings with modeled charges. Prices beyond a short window are hypothetical. Rate floors give the common positions/s required per worker for the remaining width to fit its phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|
| illustrative | 94.47 | 491.84 | 771.13 | 31,696 | 15,601 |
| slower_later | 83.19 | 432.38 | 835.76 | 31,696 | 15,601 |
| higher_overhead | 69.99 | 448.51 | 771.13 | 37,119 | 17,732 |

## Modeled event order

Peak includes full bookings and prior charges. Mean cards measures modeled occupancy through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 450.89 | 272.00 | 26.1 | 12.92 | 14.77 | already | complete |
| illustrative | barrier | 450.89 | 272.00 | 26.1 | 12.92 | 14.77 | already | complete |
| slower_later | independent | 430.51 | 272.00 | 24.5 | 16.18 | 16.18 | already | duration shortfall H2 11,770 |
| slower_later | barrier | 430.51 | 272.00 | 23.0 | 16.18 | 16.18 | already | duration shortfall H2 11,770 |
| higher_overhead | independent | 454.66 | 272.00 | 32.0 | 11.44 | 15.90 | already | duration shortfall F1 11,778 |
| higher_overhead | barrier | 454.66 | 272.00 | 26.2 | 15.25 | 15.90 | already | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for phase room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,514 | 1 | 0 | 0 | 300 | +125.3 | 31,880 |
| illustrative | 11,650 | 4 | 0 | 0 | 277–288 | +83.6 | 39,930 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +165.1 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.3 | 32,312 |
| slower_later | 11,514 | 1 | 0 | 0 | 300 | +85.2 | 31,880 |
| slower_later | 11,650 | 4 | 0 | 0 | 277–349 | +83.6 | 39,930 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | -15.2 | 37,494 |
| slower_later | 11,778 | 3 | 0 | 0 | 80–81 | +21.1 | 27,962 |
| higher_overhead | 11,514 | 1 | 0 | 0 | 300 | +97.0 | 36,546 |
| higher_overhead | 11,650 | 4 | 0 | 0 | 277–288 | +45.2 | 47,935 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +112.0 | 43,032 |
| higher_overhead | 11,778 | 3 | 0 | 0 | 73–74 | -8.6 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `b182bb361a48b19034afabc81404cd5ce5849d96c988364d2f74d6404c365a94`
