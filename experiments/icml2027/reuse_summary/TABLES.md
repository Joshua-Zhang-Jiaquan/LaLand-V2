# Generated teacher and decoder comparisons

**Selected for comparison** — captured teacher and refresh decoder. The selected paths are candidates for a separately reviewed integrated comparison.

Four H100s compared the same generated teacher inputs. Four others compared decoder graph replay with projection refresh. Every row spans 131,072 positions. The teacher checks require identical BF16 targets across all four cards. The decoder checks cover hidden states, attention mass and gradients.

## Synchronized wall decisions

Ratios divide total reference time by total candidate time. A candidate must use strictly less wall time on every card and in each pooled order. Ties fail. Wins, ties and losses count paired windows from the candidate’s perspective. The four card ratios follow the same anonymous order within each study.

| Role | Candidate vs reference | Pass | Four card ratios | Pooled ratio | Wins / ties / losses |
|---|---|---|---|---:|---:|
| Decision | captured vs cast | Yes | 2.577201 / 2.529935 / 2.616359 / 2.624255 | 2.586978 | 16 / 0 / 0 |
| Decision | captured vs native | Yes | 2.663575 / 2.597753 / 2.693246 / 2.704875 | 2.664907 | 16 / 0 / 0 |
| Decision | cast vs native | Yes | 1.033515 / 1.026806 / 1.029387 / 1.030721 | 1.030123 | 16 / 0 / 0 |
| Decision | refresh vs graph | Yes | 1.016643 / 1.016858 / 1.017086 / 1.016721 | 1.016827 | 16 / 0 / 0 |
| Diagnostic | captured vs staged | — | 2.584958 / 2.533272 / 2.614709 / 2.628276 | 2.590343 | 16 / 0 / 0 |
| Diagnostic | staged vs cast | — | 0.996999 / 0.998683 / 1.000631 / 0.998470 | 0.998701 | 4 / 0 / 12 |

Capture requires a pass against native and, if cast-only passes against native, a pass against cast-only too. Staged eager measures staging cost and isolates capture at fixed staging. It cannot be selected.

## Run order and both clocks

First means earlier within that pair, even if another path ran before both. Durations are total wall / CUDA event milliseconds divided by complete rows. Each teacher window covers two rows per path. Each decoder window covers one. Repeated rows do not add independent cards. Events are descriptive.

| Candidate vs reference | First | Windows | Rows per path | Reference ms | Candidate ms | Wall ratio | Event ratio | Wins / ties / losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| captured vs cast | Both orders | 16 | 32 | 1456.0837 / 1456.0513 | 562.8512 / 562.8371 | 2.586978 | 2.586985 | 16 / 0 / 0 |
| captured vs cast | cast | 8 | 16 | 1458.3573 / 1458.3205 | 562.8127 / 562.8000 | 2.591195 | 2.591188 | 8 / 0 / 0 |
| captured vs cast | captured | 8 | 16 | 1453.8101 / 1453.7821 | 562.8897 / 562.8742 | 2.582762 | 2.582783 | 8 / 0 / 0 |
| captured vs native | Both orders | 16 | 32 | 1499.9459 / 1499.9123 | 562.8512 / 562.8371 | 2.664907 | 2.664914 | 16 / 0 / 0 |
| captured vs native | native | 8 | 16 | 1502.2743 / 1502.2294 | 562.8127 / 562.8000 | 2.669226 | 2.669206 | 8 / 0 / 0 |
| captured vs native | captured | 8 | 16 | 1497.6175 / 1497.5952 | 562.8897 / 562.8742 | 2.660588 | 2.660621 | 8 / 0 / 0 |
| cast vs native | Both orders | 16 | 32 | 1499.9459 / 1499.9123 | 1456.0837 / 1456.0513 | 1.030123 | 1.030123 | 16 / 0 / 0 |
| cast vs native | native | 8 | 16 | 1499.4183 / 1499.3842 | 1455.0248 / 1454.9970 | 1.030510 | 1.030507 | 8 / 0 / 0 |
| cast vs native | cast | 8 | 16 | 1500.4735 / 1500.4404 | 1457.1426 / 1457.1056 | 1.029737 | 1.029740 | 8 / 0 / 0 |
| refresh vs graph | Both orders | 16 | 16 | 2825.5797 / 2825.5616 | 2778.8209 / 2778.8030 | 1.016827 | 1.016827 | 16 / 0 / 0 |
| refresh vs graph | graph | 8 | 8 | 2825.6483 / 2825.6305 | 2778.8972 / 2778.8795 | 1.016824 | 1.016824 | 8 / 0 / 0 |
| refresh vs graph | refresh | 8 | 8 | 2825.5110 / 2825.4926 | 2778.7446 / 2778.7265 | 1.016830 | 1.016830 | 8 / 0 / 0 |
| captured vs staged | Both orders | 16 | 32 | 1457.9779 / 1457.9368 | 562.8512 / 562.8371 | 2.590343 | 2.590335 | 16 / 0 / 0 |
| captured vs staged | staged | 8 | 16 | 1458.3596 / 1458.3188 | 562.7691 / 562.7536 | 2.591400 | 2.591398 | 8 / 0 / 0 |
| captured vs staged | captured | 8 | 16 | 1457.5963 / 1457.5549 | 562.9333 / 562.9206 | 2.589288 | 2.589272 | 8 / 0 / 0 |
| staged vs cast | Both orders | 16 | 32 | 1456.0837 / 1456.0513 | 1457.9779 / 1457.9368 | 0.998701 | 0.998707 | 4 / 0 / 12 |
| staged vs cast | cast | 8 | 16 | 1458.3573 / 1458.3205 | 1458.6480 / 1458.6145 | 0.999801 | 0.999798 | 3 / 0 / 5 |
| staged vs cast | staged | 8 | 16 | 1453.8101 / 1453.7821 | 1457.3078 / 1457.2592 | 0.997600 | 0.997614 | 1 / 0 / 7 |

## Allocator peaks and time outside measured windows

Allocated and reserved peaks are maxima across cards and may occur separately. Both engines remain resident during decoder timing. Teacher windows retain both sessions and two target references. These measurements include allocator history.

| Study | Phase | Path or activity | Mean outside ms per card | Allocated GiB | Reserved GiB |
|---|---|---|---:|---:|---:|
| teacher | setup | captured | 668.178 | 1.256 | 1.338 |
| teacher | setup | close | 6.874 | 1.494 | 2.531 |
| teacher | setup | fixture | 4411.788 | 0.746 | 0.748 |
| teacher | setup | staged | 16.346 | 0.930 | 0.939 |
| teacher | verification | final | 22500.539 | 2.304 | 2.531 |
| teacher | verification | initial | 20329.738 | 2.304 | 2.531 |
| teacher | Timed | captured | — | 1.925 | 2.531 |
| teacher | Timed | cast | — | 2.147 | 2.531 |
| teacher | Timed | native | — | 1.964 | 2.531 |
| teacher | Timed | staged | — | 1.925 | 2.531 |
| decoder | setup | common | 7078.560 | 2.896 | 2.902 |
| decoder | setup | graph | 1820.363 | 10.323 | 10.650 |
| decoder | setup | refresh | 1451.199 | 10.961 | 18.434 |
| decoder | verification | verification | Unmeasured | 6.660 | 20.643 |
| decoder | Timed | graph | — | 5.248 | 20.643 |
| decoder | Timed | refresh | — | 5.248 | 20.643 |

Decoder verification includes warmups and has no separate clock. Neither an eager decoder nor a complete training update was timed here. No training credit or authorization follows from these generated results. A new rate requires exact six-update replay with save and restart, target verification where applicable, and independent timing over 20 warmup and 100 measured updates.
