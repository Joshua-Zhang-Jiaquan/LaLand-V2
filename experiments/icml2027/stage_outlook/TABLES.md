# What could constrain the last two widths?

Closed allocations contribute 429.73 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Open requests commit 32 of 32 cards at these cutoffs. All costs are H100-hours.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,514 | 100 after warmup | 59,591 | 11,650 | 277 |
| F2 | 11,394 | Full tail | 58,420 | 11,514 | 300 |
| H1 | 11,394 | Full tail | 57,607 | 11,514 | 300 |
| H2 | 11,002 | 100 after warmup | 57,314 | 11,394 | 392 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 203.75 | 169.20 | 127.05 |
| reserve | 0.00 | 0.00 | 700.00 |
| campaign | 830.20 | 169.20 | 6500.60 |

## If every remaining interval closes cleanly

Each estimate replaces outstanding bookings with modeled charges. Prices beyond a short window are hypothetical. Rate floors give the common positions/s required per worker for the remaining width to fit its phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|
| illustrative | 86.62 | 491.93 | 770.71 | 37,297 | 15,601 |
| slower_later | 53.34 | 404.38 | 881.39 | 37,297 | 15,601 |
| higher_overhead | 49.71 | 448.60 | 770.71 | 44,924 | 17,732 |

## Modeled event order

Peak includes full bookings and prior charges. Mean cards measures modeled occupancy through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 426.26 | 254.98 | 24.2 | 17.26 | 19.17 | H2 11,394 | complete |
| illustrative | barrier | 447.51 | 272.00 | 24.2 | 17.26 | 19.17 | H2 11,394 | complete |
| slower_later | independent | 460.22 | 265.98 | 29.5 | 15.99 | 20.57 | H2 11,394 | duration shortfall F2 11,770 |
| slower_later | barrier | 487.13 | 272.00 | 24.4 | 20.57 | 20.57 | H2 11,394 | duration shortfall F2 11,770 |
| higher_overhead | independent | 456.53 | 204.00 | 32.0 | 11.44 | 15.81 | H2 11,394 | duration shortfall F1 11,778 |
| higher_overhead | barrier | 468.83 | 272.00 | 24.4 | 20.21 | 20.91 | H2 11,394 | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for phase room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,394 | 1 | 0 | 0 | 392 | +125.3 | 38,295 |
| illustrative | 11,514 | 3 | 0 | 0 | 300 | +126.7 | 31,880 |
| illustrative | 11,650 | 4 | 0 | 0 | 277–286 | +83.6 | 39,930 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +167.9 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.1 | 32,312 |
| slower_later | 11,394 | 1 | 0 | 0 | 392 | +125.3 | 38,295 |
| slower_later | 11,514 | 3 | 0 | 0 | 300 | +87.0 | 31,880 |
| slower_later | 11,650 | 4 | 0 | 0 | 277–346 | +83.6 | 39,930 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | -10.8 | 37,494 |
| slower_later | 11,778 | 1 | 0 | 0 | 80 | +21.5 | 27,962 |
| higher_overhead | 11,394 | 1 | 0 | 0 | 392 | +87.9 | 43,479 |
| higher_overhead | 11,514 | 3 | 0 | 0 | 300 | +98.6 | 36,546 |
| higher_overhead | 11,650 | 4 | 0 | 0 | 277–286 | +45.2 | 47,935 |
| higher_overhead | 11,770 | 3 | 0 | 0 | 510 | +116.9 | 43,032 |
| higher_overhead | 11,778 | 1 | 0 | 0 | 73 | -8.3 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `c7d8c5f768af399abc32f75c45c00afada8213a7e1933e1d24b5f6bde9823e3f`
