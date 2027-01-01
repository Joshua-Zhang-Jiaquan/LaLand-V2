# Generated D2 unit timings on eight H100s

Four cards compared eager decoder checkpointing with graph replay. Four other cards compared native vocabulary loss with reusable FP32 scratch. Each comparison uses 4,096 positions and preserves its own arithmetic checks.

A green signal requires lower overall candidate wall time on every card and lower pooled time in each run order. Ties fail that condition. The ratio divides total baseline time by total candidate time. Values above one favor the candidate.

| Study | Green signal | Faster cards | Wall ratio | Card ratios, min / median / max |
|---|---|---:|---:|---:|
| Decoder | Yes | 4/4 | 3.00297 | 2.98881 / 2.99597 / 3.03099 |
| Vocabulary | Yes | 4/4 | 1.01120 | 1.00790 / 1.01195 / 1.01302 |

## Synchronized wall time

Times are milliseconds per call. Each decoder pair compares two four-call windows. Each vocabulary pair compares two individual segments. Wins, ties and losses count paired windows or segments from the candidate’s perspective.

| Study | First path | Pairs | Calls per path | Baseline ms | Candidate ms | Ratio | Wins / ties / losses |
|---|---|---:|---:|---:|---:|---:|---:|
| Decoder | Both orders | 16 | 64 | 265.24451 | 88.32751 | 3.00297 | 16 / 0 / 0 |
| Decoder | eager | 8 | 32 | 261.17621 | 88.28974 | 2.95817 | 8 / 0 / 0 |
| Decoder | graph | 8 | 32 | 269.31280 | 88.36529 | 3.04772 | 8 / 0 / 0 |
| Vocabulary | Both orders | 64 | 64 | 53.57827 | 52.98487 | 1.01120 | 64 / 0 / 0 |
| Vocabulary | native | 32 | 32 | 53.58815 | 52.98138 | 1.01145 | 32 / 0 / 0 |
| Vocabulary | scratch | 32 | 32 | 53.56838 | 52.98835 | 1.01095 | 32 / 0 / 0 |

## CUDA events

Stream spans are milliseconds per call. The decoder reports the entire unit. Vocabulary backward includes segment replay.

| Span | Baseline ms | Candidate ms | Ratio |
|---|---:|---:|---:|
| Decoder | 265.23742 | 88.32304 | 3.00304 |
| Vocabulary forward | 14.90230 | 13.63999 | 1.09254 |
| Vocabulary backward | 38.64546 | 39.31576 | 0.98295 |

## Memory and setup

Each value is the largest reported allocator peak across four devices. Peaks can occur on different cards. Decoder graph pools remain present in both timed paths. Vocabulary memory covers both paths and all checks.

| Phase | Allocated GiB | Reserved GiB |
|---|---:|---:|
| Eager before graph | 7.931 | 8.014 |
| Graph setup | 8.035 | 15.459 |
| Eager timed | 8.569 | 15.721 |
| Graph timed | 1.801 | 15.721 |
| Decoder verification | 13.137 | 20.293 |
| Vocabulary run | 5.195 | 5.779 |

Decoder capture averaged 1268.311 ms per card outside timing. The maximum vocabulary board estimate was 6.454 GiB. End readings can miss external peaks. The decoder has no equivalent board estimate.

These generated component timings omit complete training updates and distributed gradient synchronization. They give no end-to-end rate, training credit or deployment approval.
