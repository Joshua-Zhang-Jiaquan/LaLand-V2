# What does another predictive state transition cost?

The table estimates dense matrix work in the [generated 131K update](../generated_step/ROWS.md). Only D2 is proposed for the numerical and timing studies. Counts are in **PFLOPs per global update** across eight H100s, with two FLOPs per multiply-accumulate. The derivative column excludes repeated forwards. The final two columns describe one rank.

| Steps | Path | Teacher | Student forward | Derivative | Segment replay | Inner replay | Outer replay | Total | Two plain | One of each |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Native | 0.424815 | 0.798586 | 1.596517 | 0.798586 | 0.638969 | 0.748644 | 5.006116 | 0.675295 | 0.576235 |
| 1 | Candidate | 0.424815 | 0.798586 | 1.596517 | 0.798586 | 0.000000 | 0.000000 | 3.618504 | 0.485678 | 0.418948 |
| 2 | Native | 0.424815 | 0.799982 | 1.599308 | 0.799982 | 0.638969 | 0.749953 | 5.013009 | 0.676156 | 0.577096 |
| 2 | Candidate | 0.424815 | 0.799982 | 1.599308 | 0.799982 | 0.000000 | 0.000000 | 3.624087 | 0.486376 | 0.419646 |

A second invocation adds 665,600 student matrix FLOPs per position and 640 per 4,096-position segment in forward. It shares all 281,920 projection weights and the existing normalization parameters. For this update the incremental matrix work is **0.154%** of the one-step candidate with its teacher included.

For D2, removing two levels of recomputation reduces modeled matrix work by **27.71%**. The teacher accounts for 11.72% of the candidate total. Four ranks process two plain rows each. The other four process one of each kind and have 13.72% less modeled work.

The deterministic and DDIM variants use the same matrix shapes at a fixed step count. Nonlinear operations, Gaussian initialization, index work, memory traffic, synchronization and launch overhead can change their relative speeds. These estimates cannot establish hardware throughput or cost to reach a given loss.

[Derivation and checks](README.md)
