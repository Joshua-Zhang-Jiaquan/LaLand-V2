# What could constrain the last two widths?

Closed allocations contribute 347.96 of 500 qualifying H100-hours. The clock excludes 98.56 from interrupted saves. Open requests commit 32 of 32 cards at these cutoffs. All costs are H100-hours.

| Reader | Last close | Rate source | Positions/s | Open stop | Minutes |
|---|---:|---|---:|---:|---:|
| F1 | 11,394 | Full tail | 59,963 | 11,514 | 300 |
| F2 | 11,002 | 100 after warmup | 59,068 | 11,394 | 382 |
| H1 | 11,002 | 100 after warmup | 58,386 | 11,394 | 386 |
| H2 | 11,002 | 100 after warmup | 57,314 | 11,394 | 392 |

| Phase | Charged | Booked | Remaining |
|---|---:|---:|---:|
| finalist | 119.83 | 194.67 | 185.51 |
| reserve | 0.00 | 0.00 | 700.00 |
| campaign | 746.28 | 194.67 | 6559.05 |

## If every remaining interval closes cleanly

Each estimate replaces outstanding bookings with modeled charges. Prices beyond a short window are hypothetical. Rate floors give the common positions/s required per worker for the remaining width to fit its phase, holding other widths fixed.

| Case | Finalist left | Reserve left | Optimizer clock | 262K rate floor | 524K rate floor |
|---|---:|---:|---:|---:|---:|
| illustrative | 80.07 | 493.30 | 767.43 | 40,234 | 15,601 |
| slower_later | 36.38 | 392.78 | 899.62 | 40,234 | 15,601 |
| higher_overhead | 29.79 | 450.10 | 767.43 | 50,752 | 17,732 |

## Modeled event order

Peak includes full bookings and prior charges. Mean cards measures modeled occupancy through the first conflict or completion. End and latest window are hours from a common fresh start with no queue or review delay. A shortfall leaves the affected request unresolved.

| Case | Order | Peak finalist | Peak reserve | Mean cards | End | Latest window | 500 reached | Outcome |
|---|---|---:|---:|---:|---:|---:|---|---|
| illustrative | independent | 453.95 | 272.00 | 29.4 | 17.26 | 19.17 | F2 11,514 | complete |
| illustrative | barrier | 464.98 | 272.00 | 29.4 | 17.26 | 19.17 | H2 11,514 | complete |
| slower_later | independent | 499.87 | 290.50 | 30.6 | 20.36 | 21.63 | F2 11,514 | duration shortfall H1 11,770 |
| slower_later | barrier | 499.87 | 272.00 | 25.1 | 24.48 | 24.48 | H1 11,514 | duration shortfall H1 11,770 |
| higher_overhead | independent | 488.70 | 272.00 | 32.0 | 14.62 | 20.91 | F2 11,514 | duration shortfall F1 11,778 |
| higher_overhead | barrier | 494.61 | 272.00 | 29.5 | 20.21 | 20.91 | H2 11,514 | duration shortfall F1 11,778 |

## Independent order by stop

Wait counts distinct readers delayed for phase room. Shortened counts windows below the preferred length. Margin is the smallest requested minus modeled duration in minutes. Required rate is the highest individual minimum for the modeled windows.

| Case | Stop | Readers | Wait | Shortened | Minutes | Margin | Required rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| illustrative | 11,394 | 3 | 0 | 0 | 382–392 | +122.8 | 39,337 |
| illustrative | 11,514 | 4 | 0 | 0 | 300 | +126.7 | 31,880 |
| illustrative | 11,650 | 4 | 0 | 0 | 275–286 | +82.7 | 40,248 |
| illustrative | 11,770 | 4 | 0 | 0 | 510 | +167.9 | 37,494 |
| illustrative | 11,778 | 4 | 0 | 0 | 73–74 | +20.1 | 32,312 |
| slower_later | 11,394 | 3 | 0 | 0 | 382–392 | +122.8 | 39,337 |
| slower_later | 11,514 | 4 | 0 | 0 | 300 | +87.0 | 31,880 |
| slower_later | 11,650 | 4 | 0 | 1 | 316–341 | +71.7 | 34,606 |
| slower_later | 11,770 | 4 | 0 | 0 | 510 | -10.8 | 37,494 |
| slower_later | 11,778 | 2 | 0 | 0 | 88 | +21.5 | 24,234 |
| higher_overhead | 11,394 | 3 | 0 | 0 | 382–392 | +86.1 | 44,708 |
| higher_overhead | 11,514 | 4 | 0 | 0 | 300 | +98.6 | 36,546 |
| higher_overhead | 11,650 | 4 | 0 | 0 | 275–286 | +44.3 | 48,354 |
| higher_overhead | 11,770 | 4 | 0 | 0 | 510 | +115.1 | 43,032 |
| higher_overhead | 11,778 | 1 | 0 | 0 | 73 | -8.1 | 86,993 |

[Assumptions and reproduction](README.md) · Public cut `66ee66a1d0c7e7e4a795732e4d77d3609da37a6479f56c1193b0150209c84e67`
