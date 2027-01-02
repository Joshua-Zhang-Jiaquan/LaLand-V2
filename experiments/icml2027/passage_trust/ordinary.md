# Guarded passage reads on ordinary histories

The 240 histories of 16,384 tokens form 120 reciprocal pairs, 30 per domain. F2 at step 11,778 uses a 4K neural window for the final 256 predictions. Each gain averages both directions of a pair. Positive gains in nats per target favor `guard`.

`guard` mixes an equal-weight passage histogram into the native part of `safe` and preserves the sparse increments. If the worst-case cumulative excess loss relative to `safe` would exceed log 2, it uses `safe` for that prediction and the rest of the suffix.

`rotate` shifts values by half the opening blocks. `donor` takes the retrieval opening from the partner. `exchange` also changes the opening used by `safe`. Each runs its own guard. `recent` uses the cropped calibrated reader and `native` uses the base model.

The earlier readers `read` and `flat` use retrieval scores and equal weights, respectively. `plain` applies the same stop rule while mixing the whole distribution. `all` preserves the sparse increments without stopping. `prefix` limits that policy to the first 41 predictions. `prior` runs throughout and raises the prior probability of a zero rate from 1/4 to 1/2.

## Development decisions

A robust gain requires a positive joint lower limit and a positive trimmed gain. Decisions use unrounded estimates. A dagger marks a zero-scale comparison, which cannot pass an interval check.

| Criterion | Requirement | Result |
| --- | ---: | ---: |
| Association | Robust gains over `safe`, `rotate` and `donor`, mean over `safe` ≥ 0.002 | Did not pass |
| Distance | Robust gains over `recent` and `exchange` | Passed |
| Retain | Joint lower limit and trimmed gain both > −0.002 against `read` and `flat` | Did not pass |
| Advance | Association, distance and retention all pass | Did not pass |
| Shield | Robust gain over `plain`, diagnostic only | Did not pass |
| Budget | Robust gain over `all`, diagnostic only | Did not pass |

## Paired loss differences

All 12 contrasts share 10,000 draws of pairs within each domain (PCG64 seed 42). The panel’s joint limits use the 97.5th percentile of the maximum absolute standardized deviation, 2.9908646. Pointwise limits use the 2.5th and 97.5th percentiles.

Wins and losses refer to `guard`. Absolute gains at most 10⁻¹² count as ties. Trimming drops the three largest positive pair gains or all positive pairs if fewer than three.

| Left − right | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| safe − guard | +0.0091913 | [+0.0045719, +0.0138108] | [+0.0063028, +0.0123448] | 66 / 54 / 0 | 3 | +0.0077003 |
| rotate − guard | +0.0029188 | [-0.0000417, +0.0058794] | [+0.0010856, +0.0049440] | 73 / 47 / 0 | 3 | +0.0016935 |
| donor − guard | +0.0116903 | [+0.0070525, +0.0163281] | [+0.0087920, +0.0148510] | 99 / 21 / 0 | 3 | +0.0101944 |
| recent − guard | +0.0728672 | [+0.0304467, +0.1152878] | [+0.0491773, +0.1041655] | 103 / 17 / 0 | 3 | +0.0532926 |
| exchange − guard | +0.0750642 | [+0.0327163, +0.1174121] | [+0.0515038, +0.1061296] | 107 / 13 / 0 | 3 | +0.0555066 |
| native − guard | +0.4305463 | [+0.3146440, +0.5464486] | [+0.3584758, +0.5093123] | 120 / 0 / 0 | 3 | +0.3917242 |
| flat − guard | -0.0015797 | [-0.0028449, -0.0003145] | [-0.0024324, -0.0007847] | 60 / 60 / 0 | 3 | -0.0017706 |
| read − guard | -0.0016838 | [-0.0029997, -0.0003678] | [-0.0025772, -0.0008667] | 52 / 68 / 0 | 3 | -0.0018909 |
| plain − guard | +0.0006237 | [-0.0006166, +0.0018640] | [-0.0001360, +0.0014879] | 70 / 50 / 0 | 3 | +0.0000762 |
| all − guard | -0.0014015 | [-0.0025257, -0.0002774] | [-0.0021912, -0.0007177] | 57 / 45 / 18 | 3 | -0.0014799 |
| prefix − guard | +0.0073499 | [+0.0032473, +0.0114526] | [+0.0047847, +0.0101854] | 62 / 58 / 0 | 3 | +0.0058488 |
| prior − guard | -0.0015405 | [-0.0025838, -0.0004973] | [-0.0022756, -0.0009116] | 51 / 69 / 0 | 3 | -0.0016206 |

## Paired gains by domain

| Left − right | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| safe − guard | +0.0059107 | +0.0187811 | +0.0038676 | +0.0082059 |
| rotate − guard | +0.0017885 | +0.0071375 | +0.0021403 | +0.0006091 |
| donor − guard | +0.0081958 | +0.0212814 | +0.0064488 | +0.0108351 |
| recent − guard | +0.0922711 | +0.0776735 | +0.0507149 | +0.0708095 |
| exchange − guard | +0.0950285 | +0.0812674 | +0.0528486 | +0.0711121 |
| native − guard | +0.3867578 | +0.4978485 | +0.3972068 | +0.4403722 |
| flat − guard | -0.0007770 | -0.0014701 | -0.0012831 | -0.0027887 |
| read − guard | -0.0007184 | -0.0015889 | -0.0014367 | -0.0029910 |
| plain − guard | +0.0018516 | +0.0010492 | -0.0001239 | -0.0002821 |
| all − guard | -0.0014953 | -0.0010974 | -0.0008429 | -0.0021705 |
| prefix − guard | +0.0047151 | +0.0171169 | +0.0025048 | +0.0050629 |
| prior − guard | -0.0018234 | -0.0009010 | -0.0012933 | -0.0021445 |

## Negative log likelihood in nats per target

| Reader | Overall | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| guard | 3.2513255 | 3.5348862 | 4.4337493 | 2.6964986 | 2.3401677 |
| safe | 3.2605168 | 3.5407970 | 4.4525304 | 2.7003662 | 2.3483736 |
| rotate | 3.2542443 | 3.5366747 | 4.4408868 | 2.6986389 | 2.3407768 |
| donor | 3.2630158 | 3.5430820 | 4.4550307 | 2.7029474 | 2.3510028 |
| recent | 3.3241927 | 3.6271573 | 4.5114228 | 2.7472135 | 2.4109771 |
| exchange | 3.3263896 | 3.6299148 | 4.5150168 | 2.7493472 | 2.4112798 |
| native | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |
| flat | 3.2497457 | 3.5341092 | 4.4322792 | 2.6952155 | 2.3373790 |
| read | 3.2496417 | 3.5341678 | 4.4321604 | 2.6950619 | 2.3371767 |
| plain | 3.2519492 | 3.5367379 | 4.4347985 | 2.6963748 | 2.3398855 |
| all | 3.2499239 | 3.5333909 | 4.4326519 | 2.6956557 | 2.3379971 |
| prefix | 3.2586754 | 3.5396014 | 4.4508662 | 2.6990034 | 2.3452306 |
| prior | 3.2497849 | 3.5330628 | 4.4328484 | 2.6952053 | 2.3380232 |

These panels reuse development histories. They cannot establish gains on an independent population.

## Query count and retained storage

**Ineligible for timing.** The primary reader skipped 24,197 of 61,440 lookups (39.38%). The work check passed. It requires reducing both lookups and value-token reads by at least one quarter.

The opening index required 2,505,276 array bytes per history. Its construction and the earlier adaptive forecast still run. Each control is charged for its own lookups. Hits count lookups with at least one matching block. Stopped counts suffixes that ended with at least one skipped lookup.

| Arm | Lookups | Hits | Stopped | Posting increments | Blocks | Value tokens | Distinct IDs summed |
|---|---:|---:|---:|---:|---:|---:|---:|
| guard | 37,243 | 37,243 | 140 | 6,759,630 | 148,972 | 19,068,416 | 7,969,514 |
| rotate | 35,645 | 35,645 | 150 | 6,537,459 | 142,580 | 18,250,240 | 7,677,167 |
| donor | 20,456 | 20,456 | 225 | 1,997,612 | 81,819 | 10,472,832 | 4,819,042 |
| exchange | 19,929 | 19,929 | 225 | 1,944,428 | 79,711 | 10,203,008 | 4,696,597 |
| plain | 31,213 | 31,213 | 161 | 5,811,738 | 124,852 | 15,981,056 | 6,962,722 |
| all | 61,440 | 61,440 | 0 | 11,165,244 | 245,760 | 31,457,280 | 13,882,967 |
| prefix | 9,840 | 9,840 | 240 | 1,769,314 | 39,360 | 5,038,080 | 2,222,983 |
| prior | 61,440 | 61,440 | 0 | 11,165,244 | 245,760 | 31,457,280 | 13,882,967 |

## Contribution by target after scoring

Present means the parent offered a positive sparse increment for the observed word. Contributions divide by all targets. Skips have zero gain.

| Group | Targets | Lookups | Gain in nats |
|---|---:|---:|---:|
| present | 27,130 | 17,777 | -0.00316948 |
| absent | 34,310 | 19,466 | +0.01236081 |

Guard allocated 0.014066 mean probability mass to retrieved histograms, including skips, with maximum 0.124993. The worst observed excess loss for any prefix was 0.69309546 nats against a limit of 0.69314718. Across all paths the largest discrepancy from independent likelihood products was 2.03e-14 nats.

Logical work counts cannot establish wall time or GPU cost.
