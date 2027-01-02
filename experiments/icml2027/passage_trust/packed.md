# Guarded passage reads on packed histories

The 40 histories of 524,288 tokens form 20 reciprocal pairs, 10 per domain. F2 at step 11,778 uses a 4K neural window for the final 256 predictions. Each gain averages both directions of a pair. Positive gains in nats per target favor `guard`.

`guard` mixes an equal-weight passage histogram into the native part of `safe` and preserves the sparse increments. If the worst-case cumulative excess loss relative to `safe` would exceed log 2, it uses `safe` for that prediction and the rest of the suffix.

`rotate` shifts values by half the opening blocks. `donor` takes the retrieval opening from the partner. `exchange` also changes the opening used by `safe`. Each runs its own guard. `recent` uses the cropped calibrated reader and `native` uses the base model.

The earlier readers `read` and `flat` use retrieval scores and equal weights, respectively. `plain` applies the same stop rule while mixing the whole distribution. `all` preserves the sparse increments without stopping. `prefix` limits that policy to the first 41 predictions. `prior` runs throughout and raises the prior probability of a zero rate from 1/4 to 1/2.

## Development decisions

A robust gain requires a positive joint lower limit and a positive trimmed gain. Decisions use unrounded estimates. A dagger marks a zero-scale comparison, which cannot pass an interval check.

| Criterion | Requirement | Result |
| --- | ---: | ---: |
| Association | Robust gains over `safe`, `rotate` and `donor`, mean over `safe` ≥ 0.002 | Did not pass |
| Distance | Robust gains over `recent` and `exchange` | Did not pass |
| Retain | Joint lower limit and trimmed gain both > −0.002 against `read` and `flat` | Passed |
| Advance | Association, distance and retention all pass | Did not pass |
| Shield | Robust gain over `plain`, diagnostic only | Did not pass |
| Budget | Robust gain over `all`, diagnostic only | Passed |

## Paired loss differences

All 12 contrasts share 10,000 draws of pairs within each domain (PCG64 seed 42). The panel’s joint limits use the 97.5th percentile of the maximum absolute standardized deviation, 3.0659849. Pointwise limits use the 2.5th and 97.5th percentiles.

Wins and losses refer to `guard`. Absolute gains at most 10⁻¹² count as ties. Trimming drops the three largest positive pair gains or all positive pairs if fewer than three.

| Left − right | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| safe − guard | -0.0023724 | [-0.0029496, -0.0017951] | [-0.0026917, -0.0019489] | 1 / 19 / 0 | 1 | -0.0025124 |
| rotate − guard | +0.0001990 | [-0.0004060, +0.0008040] | [-0.0001428, +0.0006254] | 9 / 11 / 0 | 3 | -0.0000971 |
| donor − guard | -0.0004049 | [-0.0013135, +0.0005038] | [-0.0009940, +0.0001630] | 5 / 15 / 0 | 3 | -0.0006530 |
| recent − guard | +0.1025146 | [-0.1974819, +0.4025111] | [-0.0038314, +0.3099496] | 9 / 11 / 0 | 3 | -0.0028481 |
| exchange − guard | +0.0900490 | [-0.2128584, +0.3929564] | [-0.0299623, +0.3073643] | 10 / 10 / 0 | 3 | -0.0166324 |
| native − guard | +0.3818618 | [-0.0238343, +0.7875578] | [+0.1749581, +0.6751559] | 20 / 0 / 0 | 3 | +0.1817654 |
| flat − guard | +0.0009446 | [+0.0002747, +0.0016145] | [+0.0005008, +0.0013517] | 16 / 4 / 0 | 3 | +0.0007731 |
| read − guard | +0.0009218 | [+0.0002361, +0.0016076] | [+0.0004623, +0.0013372] | 16 / 4 / 0 | 3 | +0.0007452 |
| plain − guard | +0.0001566 | [-0.0002137, +0.0005268] | [+0.0000026, +0.0004210] | 17 / 3 / 0 | 3 | +0.0000022 |
| all − guard | +0.0007048 | [+0.0000038, +0.0014058] | [+0.0002426, +0.0011316] | 15 / 4 / 1 | 3 | +0.0005180 |
| prefix − guard | -0.0008609 | [-0.0017230, +0.0000013] | [-0.0014333, -0.0003297] | 2 / 18 / 0 | 2 | -0.0010709 |
| prior − guard | -0.0007593 | [-0.0012203, -0.0002984] | [-0.0010620, -0.0004809] | 1 / 19 / 0 | 1 | -0.0008093 |

## Paired gains by domain

| Left − right | English | Chinese |
| --- | ---: | ---: |
| safe − guard | -0.0023506 | -0.0023941 |
| rotate − guard | +0.0002647 | +0.0001332 |
| donor − guard | -0.0002637 | -0.0005460 |
| recent − guard | +0.2034674 | +0.0015618 |
| exchange − guard | +0.2010726 | -0.0209745 |
| native − guard | +0.4726013 | +0.2911222 |
| flat − guard | +0.0014105 | +0.0004788 |
| read − guard | +0.0013866 | +0.0004571 |
| plain − guard | +0.0002749 | +0.0000383 |
| all − guard | +0.0010844 | +0.0003252 |
| prefix − guard | -0.0010058 | -0.0007160 |
| prior − guard | -0.0004955 | -0.0010231 |

## Negative log likelihood in nats per target

| Reader | Overall | English | Chinese |
| --- | ---: | ---: | ---: |
| guard | 4.0670145 | 3.5060331 | 4.6279959 |
| safe | 4.0646421 | 3.5036824 | 4.6256018 |
| rotate | 4.0672134 | 3.5062978 | 4.6281291 |
| donor | 4.0666096 | 3.5057693 | 4.6274498 |
| recent | 4.1695291 | 3.7095005 | 4.6295576 |
| exchange | 4.1570635 | 3.7071056 | 4.6070213 |
| native | 4.4488762 | 3.9786344 | 4.9191180 |
| flat | 4.0679591 | 3.5074435 | 4.6284746 |
| read | 4.0679363 | 3.5074197 | 4.6284529 |
| plain | 4.0671710 | 3.5063079 | 4.6280341 |
| all | 4.0677192 | 3.5071174 | 4.6283210 |
| prefix | 4.0661536 | 3.5050273 | 4.6272798 |
| prior | 4.0662551 | 3.5055375 | 4.6269727 |

These panels reuse development histories. They cannot establish gains on an independent population.

## Query count and retained storage

**Ineligible for timing.** The primary reader skipped 6,406 of 10,240 lookups (62.56%). The work check passed. It requires reducing both lookups and value-token reads by at least one quarter.

The opening index required 2,996,796 array bytes per history. Its construction and the earlier adaptive forecast still run. Each control is charged for its own lookups. Hits count lookups with at least one matching block. Stopped counts suffixes that ended with at least one skipped lookup.

| Arm | Lookups | Hits | Stopped | Posting increments | Blocks | Value tokens | Distinct IDs summed |
|---|---:|---:|---:|---:|---:|---:|---:|
| guard | 3,834 | 3,834 | 36 | 1,082,286 | 15,336 | 1,963,008 | 1,194,315 |
| rotate | 3,213 | 3,213 | 37 | 902,711 | 12,852 | 1,645,056 | 959,189 |
| donor | 4,112 | 4,112 | 33 | 1,125,205 | 16,448 | 2,105,344 | 1,249,119 |
| exchange | 3,677 | 3,677 | 36 | 1,013,634 | 14,708 | 1,882,624 | 1,120,218 |
| plain | 3,163 | 3,163 | 38 | 895,481 | 12,652 | 1,619,456 | 994,220 |
| all | 10,240 | 10,240 | 0 | 2,914,425 | 40,960 | 5,242,880 | 3,178,225 |
| prefix | 1,640 | 1,640 | 40 | 464,714 | 6,560 | 839,680 | 513,129 |
| prior | 10,240 | 10,240 | 0 | 2,914,425 | 40,960 | 5,242,880 | 3,178,225 |

## Contribution by target after scoring

Present means the parent offered a positive sparse increment for the observed word. Contributions divide by all targets. Skips have zero gain.

| Group | Targets | Lookups | Gain in nats |
|---|---:|---:|---:|
| present | 3,717 | 1,502 | -0.00122247 |
| absent | 6,523 | 2,332 | -0.00114989 |

Guard allocated 0.005299 mean probability mass to retrieved histograms, including skips, with maximum 0.090589. The worst observed excess loss for any prefix was 0.69290190 nats against a limit of 0.69314718. Across all paths the largest discrepancy from independent likelihood products was 1.41e-14 nats.

Logical work counts cannot establish wall time or GPU cost.
