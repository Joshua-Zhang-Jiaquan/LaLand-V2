# Passage reads on ordinary histories

The 240 histories of 16,384 tokens form 120 reciprocal pairs, 30 per domain. Each contrast averages both directions of a pair. Positive differences in nats per target favor `read`.

`read` mixes the unchanged `safe` distribution with a token histogram from four retrieved passages. `flat` averages the same four value blocks uniformly. `rotate` shifts the selected values by half the opening blocks while keeping the ranks fixed. `donor` takes only the histogram from the partner’s opening. `exchange` uses the partner’s opening for both `safe` and the histogram. `recent` is the calibrated reader on the cropped history. `native` is the base model.

## Development decisions

A robust gain requires positive scale, a positive simultaneous lower limit and a positive trimmed gain. A dagger marks a zero-scale contrast. All decisions use unrounded estimates.

| Criterion | Requirements | Result |
| --- | ---: | ---: |
| Association | Robust gains over safe, rotate and donor, mean gain over safe ≥ 0.002 | Passed |
| Distance | Robust gains over recent and exchange | Passed |
| Weighting | Robust gain over flat, diagnostic only | Did not pass |
| Advance | Both association and distance pass | Passed |

## Paired loss differences

All seven contrasts share 10,000 draws of pairs within each domain (PCG64 seed 42). Each panel uses its own 97.5th percentile of the maximum absolute standardized deviation for simultaneous bands. The critical value here is 2.8414429. Pointwise limits use the 2.5th and 97.5th percentiles.

Wins and losses refer to `read`. Absolute gains at most 10⁻¹² count as ties. Trimming removes the three largest positive pair gains or all positive pairs if fewer than three.

| Left − right | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| safe − read | +0.0108751 | [+0.0063426, +0.0154076] | [+0.0078666, +0.0141272] | 77 / 43 / 0 | 3 | +0.0093150 |
| rotate − read | +0.0034491 | [+0.0007700, +0.0061282] | [+0.0016946, +0.0053844] | 79 / 41 / 0 | 3 | +0.0023360 |
| donor − read | +0.0144592 | [+0.0100246, +0.0188938] | [+0.0115202, +0.0176493] | 109 / 11 / 0 | 3 | +0.0129998 |
| recent − read | +0.0745510 | [+0.0341952, +0.1149068] | [+0.0506866, +0.1057742] | 105 / 15 / 0 | 3 | +0.0549615 |
| exchange − read | +0.0778220 | [+0.0375135, +0.1181305] | [+0.0539951, +0.1089351] | 109 / 11 / 0 | 3 | +0.0582339 |
| native − read | +0.4322301 | [+0.3222158, +0.5422444] | [+0.3601883, +0.5110547] | 120 / 0 / 0 | 3 | +0.3934655 |
| flat − read | +0.0001041 | [-0.0001993, +0.0004074] | [-0.0000975, +0.0003248] | 59 / 61 / 0 | 3 | -0.0000152 |

## Paired gains by domain

| Left − right | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: |
| safe − read | +0.0066292 | +0.0203700 | +0.0053042 | +0.0111969 |
| rotate − read | +0.0020912 | +0.0070940 | +0.0023892 | +0.0022221 |
| donor − read | +0.0101406 | +0.0231931 | +0.0089693 | +0.0155339 |
| recent − read | +0.0929895 | +0.0792624 | +0.0521516 | +0.0738005 |
| exchange − read | +0.0969276 | +0.0831641 | +0.0553893 | +0.0758069 |
| native − read | +0.3874762 | +0.4994374 | +0.3986435 | +0.4433632 |
| flat − read | -0.0000586 | +0.0001188 | +0.0001536 | +0.0002023 |

## Negative log likelihood in nats per target

| Reader | Overall | English | Chinese | Math | QA |
| --- | ---: | ---: | ---: | ---: | ---: |
| read | 3.2496417 | 3.5341678 | 4.4321604 | 2.6950619 | 2.3371767 |
| safe | 3.2605168 | 3.5407970 | 4.4525304 | 2.7003662 | 2.3483736 |
| rotate | 3.2530908 | 3.5362589 | 4.4392544 | 2.6974512 | 2.3393988 |
| donor | 3.2641009 | 3.5443084 | 4.4553535 | 2.7040312 | 2.3527106 |
| recent | 3.3241927 | 3.6271573 | 4.5114228 | 2.7472135 | 2.4109771 |
| exchange | 3.3274637 | 3.6310954 | 4.5153245 | 2.7504512 | 2.4129836 |
| native | 3.6818718 | 3.9216440 | 4.9315978 | 3.0937054 | 2.7805399 |
| flat | 3.2497457 | 3.5341092 | 4.4322792 | 2.6952155 | 2.3373790 |

These comparisons reuse development histories. They cannot establish a gain on an independent population.

## Where did the gain over the intact adaptive forecast come from?

Present means the observed word had a positive sparse increment in the
adaptive forecast. Supported counts observations assigned positive mass
by the passage histogram. Contributions divide by all targets.

| Target group | Positions | Supported | Contribution in nats |
|---|---:|---:|---:|
| Present | 27,130 | 21,125 | -0.00757006 |
| Absent | 34,310 | 16,393 | +0.01844515 |

## Work in the intact reader

The index retained 2,505,276 array bytes per request. At 61,440 positions the reader used at least one block. It selected 245,760 blocks and read 31,457,280 token IDs.
It offered 13,882,967 distinct words summed across predictions, of which 13,793,359 had no positive adaptive increment. The maximum list length was 374.
The mean passage weight was 0.01815669 including empty queries. The largest was 0.12500000.
Rotation changed the histogram at 61,440 positions. The maximum error relative to the independent evidence check was 6.99e-15 nats.

Counts exclude the parent, control and verification paths. No timing inference follows.
