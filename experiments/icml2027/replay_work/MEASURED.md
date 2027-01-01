# D2 after decoder replay at 131,072 positions

One generated update spans 16 rows on eight H100s. The 64 segments per rank each have **two decoder forwards**. The checkpoint revisit returns the saved output, then the gradient graph recalculates the decoder. The earlier state_device path already skipped inner and outer replay. The counted matrix work is unchanged.

## Global matrix PFLOPs per update

| Component | First pass | Repeated forward | Derivative | Total | Share |
|---|---:|---:|---:|---:|---:|
| Frozen encoder | 0.424815 | 0.000000 | 0.000000 | 0.424815 | 11.72% |
| Decoder projections | 0.564874 | 0.564874 | 1.129748 | 2.259496 | 62.35% |
| Decoder attention | 0.021797 | 0.021797 | 0.043594 | 0.087188 | 2.41% |
| Vocabulary projections | 0.200320 | 0.200320 | 0.400641 | 0.801281 | 22.11% |
| Two state transitions | 0.002792 | 0.002792 | 0.005583 | 0.011167 | 0.31% |
| Detached target projection | 0.000429 | 0.000429 | 0.000000 | 0.000859 | 0.02% |
| Writer, plan, conditioning and pointer | 0.009769 | 0.009769 | 0.019742 | 0.039281 | 1.08% |

Total **3.624087 PFLOPs**. Decoder layers account for 64.75%. Four two-plain ranks each have 0.486376 PFLOPs. Four mixed ranks each have 0.419646 PFLOPs. Every rank still evaluates 64 frozen encoder cuts, 1,280 clean layer calls, 64 initial graphs and 64 derivative graphs.

The 124 linked segments without a CE target still receive state supervision. Even eliminating all their decoder rematerializations and derivatives would remove 11.76% of global matrix work and none on two-plain ranks. This hypothetical deletion would need independent gradient checks.

## Logical payload per rank per update

| Decoder boundary | Calls | Destination GiB |
|---|---:|---:|
| First graph input copies | 576 | 1.481 |
| VJP input copies including upstream | 640 | 2.106 |
| Independent hidden and mass clones | 128 | 0.625 |
| Independent input gradient clones | 256 | 1.320 |
| Independent parameter gradient clones | 12,608 | 32.122 |

One row retains 320 MiB of hidden outputs plus 32 mass scalars. Gradients returned to autograd have fresh storage because the next replay overwrites graph outputs. These counts exclude allocation fills, graph-pool storage and DDP.

| Rank | Active / empty tiles per pass | CE visits | FP32 logits GiB, two passes | Padded FP32 table gradients GiB |
|---|---:|---:|---:|---:|
| Two plain | 1,024 / 0 | 2,048 | 484.512 | 242.500 |
| Mixed | 513 / 31 | 1,088 | 242.374 | 121.487 |

The BF16 vocabulary table prefix is already cast once per row. Every nonempty tile retains a distinct FP32 table derivative. The linked final tile has only 64 labels but produces the whole table gradient.

## Potential projection reuse

| Stack | Weight casts now | Once per row | FP32 read GiB avoided | BF16 write GiB avoided | BF16 cache MiB |
|---|---:|---:|---:|---:|---:|
| Teacher | 5,120 | 160 | 22.705 | 11.353 | 187.500 |
| Decoder | 14,336 | 224 | 63.215 | 31.608 | 256.875 |

Assume one uncached conversion per projection use. Reuse leaves matrix FLOPs unchanged. All bytes describe tensor sizes, independent of measured device traffic, cache hits or peak live memory.

## Synchronized time requirements

The [prior integrated control](../stable_device/TABLES.md) took 26.709146 s/update. The [isolated decoder](../unit_summary/TABLES.md) saved 176.917 ms per call. Scaling that contrast to 64 calls gives a reference of 11.322688 s. The separate vocabulary scratch change saved 0.593 ms per ordinary segment in isolation. These contrasts cannot be added.

| Reference positions/s | Allowed s/update | Saving from control, s | Fraction of isolated decoder contrast required |
|---:|---:|---:|---:|
| 131,558 | 15.940893 | 10.768253 | 95.10% |
| 169,454 | 12.375937 | 14.333209 | 126.59% |

Supplied replay timing SHA-256 `559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1`. The next table uses its measured synchronized clock.

At 137,632.9 positions/s, the clock averages 15.237283 s/update. Halving the teacher sections in warmup 9–16 would save 9.77% of warmup time. Deleting those sections would save 19.54%, holding all other times fixed and reselecting the slowest rank after each change.

| Reference | Remaining s/update | Time reduction | ms/teacher cut (62) | ms/decoder segment (64) |
|---:|---:|---:|---:|---:|
| 131,558 | 0.000000 | 0.00% | 0.000 | 0.000 |
| 169,454 | 2.861346 | 18.78% | 46.151 | 44.709 |

The last two columns divide the same remaining gap by separate call counts. Each is a per-call hurdle if that change alone supplies every critical second. Warmup sensitivity excludes changes to overlap and cannot bound sustained savings. The 131,558 marker assumes four equal-rate students at 131K with zero overhead. The 169,454 marker assumes one uniform rate across the two middle widths. Neither establishes feasibility, language quality or training credit.

[Derivation, implementation priorities and checks](README.md)
