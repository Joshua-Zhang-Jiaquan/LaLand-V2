# Round four training record

[Method and schedule](../../../experiments/icml2027/cycle_four/README.md) · [Previous results](../cycle-three/README.md)

Four matched 200M runs are registered with seed 42. Each targets 10B training positions through the five context lengths. The new two-read method corrects the first estimate with the evidence change under a second query. Short hardware checks establish runtime safety only. No method conclusion is eligible below 500 aggregate training H100-hours.

## December 31 · 16K hardware qualification

All four 120-update segments closed successfully with 62,914,560 credited positions each. The table measures optimizer throughput across updates 21–120 on eight H100s per model. Memory is the maximum observed board fraction across the full 120 updates. Billed hours include startup, validation, replay and storage.

| Reader | Positions per second | Peak board | Credited H100-hours | Billed H100-hours |
|---|---:|---:|---:|---:|
| F1 | 350,180 | 92.10% | 0.4090 | 0.7467 |
| F2 | 347,427 | 90.56% | 0.4117 | 0.7489 |
| H1 | 357,435 | 90.48% | 0.4012 | 0.6400 |
| H2 | 354,335 | 90.19% | 0.4044 | 0.6778 |

The host initially read a view that did not persist scheduler closures and incorrectly required every parameter to be trainable. The corrected verifier uses authenticated receipts and checks both the full count and the trainable subset. The worker release and checkpoint payloads remained unchanged. The campaign ledger closed this wave at 263.7956 H100-hours. Qualification contributed 1.6264 credited hours to this round.

All four continuations started toward update 8,834. The eight ranks of each job replayed updates 121 and 122 within the registered tolerances. The largest sampled difference was 1.53 × 10⁻⁶. These replays were numerically close and differed at the bit level. Each worker discarded 1,048,576 replay positions and credited the corresponding real updates once. The [predictive state audit](../../../experiments/icml2027/state_loop/README.md) separates the question of a second query from the question of a second learned state transition. Neither a method decision nor a scale transfer is available from this qualification.
