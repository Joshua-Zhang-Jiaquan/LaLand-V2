# Passage reads on packed histories

The 40 histories of 524,288 tokens form 20 reciprocal pairs, 10 per domain. Each contrast averages both directions of a pair. Positive differences in nats per target favor `read`.

`read` mixes the unchanged `safe` distribution with a token histogram from four retrieved passages. `flat` averages the same four value blocks uniformly. `rotate` shifts the selected values by half the opening blocks while keeping the ranks fixed. `donor` takes only the histogram from the partner’s opening. `exchange` uses the partner’s opening for both `safe` and the histogram. `recent` is the calibrated reader on the cropped history. `native` is the base model.

## Development decisions

A robust gain requires positive scale, a positive simultaneous lower limit and a positive trimmed gain. A dagger marks a zero-scale contrast. All decisions use unrounded estimates.

| Criterion | Requirements | Result |
| --- | ---: | ---: |
| Association | Robust gains over safe, rotate and donor, mean gain over safe ≥ 0.002 | Did not pass |
| Distance | Robust gains over recent and exchange | Did not pass |
| Weighting | Robust gain over flat, diagnostic only | Did not pass |
| Advance | Both association and distance pass | Did not pass |

## Paired loss differences

All seven contrasts share 10,000 draws of pairs within each domain (PCG64 seed 42). Each panel uses its own 97.5th percentile of the maximum absolute standardized deviation for simultaneous bands. The critical value here is 2.9192570. Pointwise limits use the 2.5th and 97.5th percentiles.

Wins and losses refer to `read`. Absolute gains at most 10⁻¹² count as ties. Trimming removes the three largest positive pair gains or all positive pairs if fewer than three.

| Left − right | Gain | Joint 97.5% | Pointwise 95% | Wins / losses / ties | Removed | Trimmed gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| safe − read | -0.0032942 | [-0.0040696, -0.0025188] | [-0.0037880, -0.0027661] | 0 / 20 / 0 | 0 | -0.0032942 |
| rotate − read | +0.0007113 | [-0.0001027, +0.0015253] | [+0.0001732, +0.0012625] | 14 / 6 / 0 | 3 | +0.0003362 |
| donor − read | -0.0000662 | [-0.0012238, +0.0010914] | [-0.0008716, +0.0006795] | 10 / 10 / 0 | 3 | -0.0006241 |
| recent − read | +0.1015928 | [-0.1839761, +0.3871616] | [-0.0047461, +0.3089867] | 9 / 11 / 0 | 3 | -0.0037380 |
| exchange − read | +0.0902267 | [-0.1981030, +0.3785564] | [-0.0299531, +0.3076045] | 10 / 10 / 0 | 3 | -0.0163736 |
| native − read | +0.3809399 | [-0.0053363, +0.7672161] | [+0.1739706, +0.6742039] | 20 / 0 / 0 | 3 | +0.1807570 |
| flat − read | +0.0000228 | [-0.0000269, +0.0000724] | [-0.0000103, +0.0000568] | 10 / 10 / 0 | 3 | -0.0000001 |

## Paired gains by domain

| Left − right | English | Chinese |
| --- | ---: | ---: |
| safe − read | -0.0037373 | -0.0028511 |
| rotate − read | +0.0006354 | +0.0007873 |
| donor − read | -0.0004417 | +0.0003093 |
| recent − read | +0.2020808 | +0.0011047 |
| exchange − read | +0.2008367 | -0.0203834 |
| native − read | +0.4712147 | +0.2906651 |
| flat − read | +0.0000238 | +0.0000217 |

## Negative log likelihood in nats per target

| Reader | Overall | English | Chinese |
| --- | ---: | ---: | ---: |
| read | 4.0679363 | 3.5074197 | 4.6284529 |
| safe | 4.0646421 | 3.5036824 | 4.6256018 |
| rotate | 4.0686476 | 3.5080550 | 4.6292402 |
| donor | 4.0678701 | 3.5069780 | 4.6287622 |
| recent | 4.1695291 | 3.7095005 | 4.6295576 |
| exchange | 4.1581630 | 3.7082564 | 4.6080695 |
| native | 4.4488762 | 3.9786344 | 4.9191180 |
| flat | 4.0679591 | 3.5074435 | 4.6284746 |

These comparisons reuse development histories. They cannot establish a gain on an independent population.

## Where did the gain over the intact adaptive forecast come from?

Present means the observed word had a positive sparse increment in the
adaptive forecast. Supported counts observations assigned positive mass
by the passage histogram. Contributions divide by all targets.

| Target group | Positions | Supported | Contribution in nats |
|---|---:|---:|---:|
| Present | 3,717 | 2,039 | -0.00278079 |
| Absent | 6,523 | 2,023 | -0.00051341 |

## Work in the intact reader

The index retained 2,996,796 array bytes per request. At 10,240 positions the reader used at least one block. It selected 40,960 blocks and read 5,242,880 token IDs.
It offered 3,178,225 distinct words summed across predictions, of which 3,164,901 had no positive adaptive increment. The maximum list length was 374.
The mean passage weight was 0.00827280 including empty queries. The largest was 0.09360571.
Rotation changed the histogram at 10,240 positions. The maximum error relative to the independent evidence check was 5.76e-15 nats.

Counts exclude the parent, control and verification paths. No timing inference follows.
