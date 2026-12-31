# Keeping the native attention dimensions during incremental decoding

Each row compares 64 decisions with the original full decoder at 131K. Keys fixes the 80 key and value columns. Queries fixes the 32 local query rows.

| Input | Fixed axes | Body rows differing | Logit vectors differing | Greedy changes | Step records differing | Max logit change | Max posterior TV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| repeat | none | 29 | 26 | 0 | 26 | 0.125 | 0.004730241 |
| repeat | keys | 0 | 0 | 0 | 0 | 0 | 0 |
| repeat | queries | 29 | 26 | 0 | 26 | 0.125 | 0.004730241 |
| repeat | both | 0 | 0 | 0 | 0 | 0 | 0 |
| clean | none | 58 | 58 | 1 | 58 | 0.125 | 0.008304939 |
| clean | keys | 9 | 9 | 0 | 9 | 0.125 | 0.009685356 |
| clean | queries | 58 | 58 | 0 | 58 | 0.125 | 0.008310789 |
| clean | both | 0 | 0 | 0 | 0 | 0 | 0 |

## First difference for each step

Layer indices start at zero. Each entry counts the steps for which the first mismatch is the input to that layer's output projection. A dash means all recorded rows matched.

| Input | Fixed axes | Layer index (number of steps) |
| --- | --- | --- |
| repeat | none | 2 (1), 3 (21), 10 (1), 11 (3), 12 (2), 25 (1) |
| repeat | keys | — |
| repeat | queries | 2 (1), 3 (21), 10 (1), 11 (3), 12 (2), 25 (1) |
| repeat | both | — |
| clean | none | 1 (3), 2 (30), 3 (9), 4 (8), 9 (1), 19 (7) |
| clean | keys | 12 (1), 13 (8) |
| clean | queries | 1 (3), 2 (30), 3 (9), 4 (8), 9 (1), 19 (6), 20 (1) |
| clean | both | — |

TV denotes total variation. The [archive](trained-11394.json) includes the pointer, loss and probability checks. The inputs are generated. See the [limits](DESIGN.md).
