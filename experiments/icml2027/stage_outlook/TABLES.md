# What could constrain the last two widths?

Closed allocations contribute 317.50 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Open requests commit 32 of 32 cards at these cutoffs. All costs are H100-hours.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,002 | 100 after warmup | 59,543 | 11,394 | 379 |
| F2 | 11,002 | 100 after warmup | 59,068 | 11,394 | 382 |
| H1 | 11,002 | 100 after warmup | 58,386 | 11,394 | 386 |
| H2 | 11,002 | 100 after warmup | 57,314 | 11,394 | 392 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 88.78 | 205.20 | 206.02 |
| reserve | 0.00 | 0.00 | 700.00 |
| campaign | 715.23 | 205.20 | 6579.57 |

## If every remaining interval closes cleanly

Each estimate replaces outstanding bookings with modeled charges. Prices beyond a short window are hypothetical. Rate floors give the common positions/s required per worker for the remaining width to fit its phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|
| illustrative | 76.51 | 492.99 | 768.21 | 40,755 | 15,601 |
| slower_later | 32.74 | 392.29 | 900.62 | 40,755 | 15,601 |
| higher_overhead | 21.33 | 449.76 | 768.21 | 52,692 | 17,732 |

## Modeled event order

Peak includes full bookings and prior charges. Mean cards measures modeled occupancy through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 468.65 | 272.00 | 31.4 | 17.26 | 19.17 | H2 11,514 | complete |
| illustrative | barrier | 468.65 | 272.00 | 31.4 | 17.26 | 19.17 | H2 11,514 | complete |
| slower_later | independent | 499.77 | 293.89 | 30.6 | 20.36 | 24.22 | H1 11,514 | duration shortfall H1 11,770 |
| slower_later | barrier | 499.77 | 272.00 | 26.5 | 24.50 | 24.50 | H1 11,514 | duration shortfall H1 11,770 |
| higher_overhead | independent | 499.83 | 272.00 | 32.0 | 19.59 | 20.91 | H2 11,514 | duration shortfall F1 11,778 |
| higher_overhead | barrier | 499.83 | 272.00 | 31.4 | 20.21 | 20.91 | H2 11,514 | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for phase room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,394 | 4 | 0 | 0 | 379–392 | +121.7 | 39,661 |
| illustrative | 11,514 | 4 | 0 | 0 | 300 | +126.7 | 31,880 |
| illustrative | 11,650 | 4 | 0 | 0 | 277–286 | +83.5 | 39,930 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +167.9 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.1 | 32,312 |
| slower_later | 11,394 | 4 | 0 | 0 | 379–392 | +121.7 | 39,661 |
| slower_later | 11,514 | 4 | 0 | 0 | 300 | +87.0 | 31,880 |
| slower_later | 11,650 | 4 | 1 | 1 | 288–341 | +43.7 | 38,269 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | -10.8 | 37,494 |
| slower_later | 11,778 | 2 | 0 | 0 | 88 | +21.5 | 24,234 |
| higher_overhead | 11,394 | 4 | 0 | 0 | 379–392 | +85.2 | 45,090 |
| higher_overhead | 11,514 | 4 | 0 | 0 | 300 | +98.6 | 36,546 |
| higher_overhead | 11,650 | 4 | 0 | 1 | 261–282 | +21.8 | 51,502 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +115.1 | 43,032 |
| higher_overhead | 11,778 | 4 | 0 | 0 | 73–74 | -8.8 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `da69ac662bdc9e442103795aeda87e9a0ef8b8d2ab75b165be215c91df1ed2e3`
