# How much likelihood does the component floor retain on 131K training histories?

The 131K comparison is descriptive. These training histories were examined before the [new design](DESIGN.md). Truncation here gives the identical near posterior by construction.

All contrasts subtract the proposed prediction loss from the named alternative. Positive values favor the proposal. Signs count entire pairs. A span is a contiguous part of one recipient’s 256 targets. Worst span is cumulative excess over the near posterior, in nats. The final column counts recipients whose maximum span exceeded a quarter bit.

## Step 11,394 · 65K neural input

The sparse coefficient deficit exceeded the reporting tolerance on 2,710 of 18,432 intact targets. On 1,479 of those targets the reader could use the full posterior directly.

| Alternative | Difference [95% CI] | English | Math | + / − / tied |
|---|---:|---:|---:|---:|
| Near posterior | +0.0057904 [+0.0017490, +0.0109033] | +0.0071991 | +0.0056624 | 14 / 21 / 1 |
| Half allowance | +0.0006487 [+0.0001015, +0.0013208] | +0.0005833 | +0.0006547 | 13 / 22 / 1 |
| Cap alone | +0.0001354 [-0.0000627, +0.0003480] | +0.0007801 | +0.0000768 | 15 / 20 / 1 |
| Remove distant history | +0.0057904 [+0.0017490, +0.0109033] | +0.0071991 | +0.0056624 | 14 / 21 / 1 |
| Exchange distant history | +0.0059314 [+0.0019005, +0.0110250] | +0.0073471 | +0.0058027 | 19 / 17 / 0 |
| Uncapped | -0.0019607 [-0.0045931, -0.0001142] | -0.0029772 | -0.0018682 | 17 / 18 / 1 |
| Full posterior | +0.0012878 [-0.0021726, +0.0042487] | +0.0004165 | +0.0013670 | 27 / 8 / 1 |
| Earlier eight-token rule | +0.0041388 [+0.0010011, +0.0082593] | +0.0057222 | +0.0039949 | 14 / 21 / 1 |

| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |
|---|---:|---:|---:|---:|---:|---:|
| Component floor | 3.1348558 | 3.1406462 | 3.1407872 | 0.1117687 | 0.1732264 | 0 |
| Cap alone | 3.1349912 | 3.1406462 | 3.1407653 | 0.1017639 | 0.1731830 | 0 |
| Half allowance | 3.1355046 | 3.1406462 | 3.1407097 | 0.0669688 | 0.1623923 | 0 |
| Uncapped | 3.1328952 | 3.1406462 | 3.1407961 | 0.3647350 | 3.7406655 | 16 |
| Full posterior | 3.1361437 | 3.1406462 | 3.1425955 | 1.7294276 | 7.5085366 | 58 |
| Near posterior | 3.1406462 | 3.1406462 | 3.1406462 | 0.0000000 | 0.0000000 | 0 |
| Earlier eight-token rule | 3.1389946 | 3.1406462 | 3.1406507 | 0.0115889 | 0.1270697 | 0 |

## Step 11,394 · 131K neural input

The sparse coefficient deficit exceeded the reporting tolerance on 2,712 of 18,432 intact targets. On 1,481 of those targets the reader could use the full posterior directly.

| Alternative | Difference [95% CI] | English | Math | + / − / tied |
|---|---:|---:|---:|---:|
| Near posterior | +0.0056785 [+0.0017399, +0.0106816] | +0.0071107 | +0.0055483 | 14 / 21 / 1 |
| Half allowance | +0.0006124 [+0.0001091, +0.0012169] | +0.0005948 | +0.0006139 | 13 / 22 / 1 |
| Cap alone | +0.0001252 [-0.0000594, +0.0003195] | +0.0006084 | +0.0000812 | 15 / 20 / 1 |
| Remove distant history | +0.0056785 [+0.0017399, +0.0106816] | +0.0071107 | +0.0055483 | 14 / 21 / 1 |
| Exchange distant history | +0.0058195 [+0.0018792, +0.0108148] | +0.0072521 | +0.0056893 | 19 / 17 / 0 |
| Uncapped | -0.0017799 [-0.0040092, -0.0001239] | -0.0031334 | -0.0016569 | 17 / 18 / 1 |
| Full posterior | +0.0014974 [-0.0016558, +0.0043141] | +0.0002939 | +0.0016068 | 27 / 8 / 1 |
| Earlier eight-token rule | +0.0040478 [+0.0009054, +0.0081699] | +0.0056423 | +0.0039029 | 14 / 21 / 1 |

| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |
|---|---:|---:|---:|---:|---:|---:|
| Component floor | 3.1385504 | 3.1442289 | 3.1443699 | 0.1119365 | 0.1732273 | 0 |
| Cap alone | 3.1386756 | 3.1442289 | 3.1443487 | 0.1027951 | 0.1731828 | 0 |
| Half allowance | 3.1391627 | 3.1442289 | 3.1442935 | 0.0675182 | 0.1624376 | 0 |
| Uncapped | 3.1367705 | 3.1442289 | 3.1443788 | 0.3672983 | 3.8012027 | 16 |
| Full posterior | 3.1400478 | 3.1442289 | 3.1461901 | 1.7477573 | 7.5064254 | 58 |
| Near posterior | 3.1442289 | 3.1442289 | 3.1442289 | 0.0000000 | 0.0000000 | 0 |
| Earlier eight-token rule | 3.1425982 | 3.1442289 | 3.1442334 | 0.0115889 | 0.1270697 | 0 |

## Step 10,882 · 65K neural input

The sparse coefficient deficit exceeded the reporting tolerance on 2,691 of 18,432 intact targets. On 1,494 of those targets the reader could use the full posterior directly.

| Alternative | Difference [95% CI] | English | Math | + / − / tied |
|---|---:|---:|---:|---:|
| Near posterior | +0.0060499 [+0.0018214, +0.0115114] | +0.0099793 | +0.0056927 | 14 / 21 / 1 |
| Half allowance | +0.0006910 [+0.0001209, +0.0013928] | +0.0010464 | +0.0006587 | 13 / 22 / 1 |
| Cap alone | +0.0001127 [-0.0000541, +0.0002836] | +0.0004827 | +0.0000790 | 15 / 20 / 1 |
| Remove distant history | +0.0060499 [+0.0018214, +0.0115114] | +0.0099793 | +0.0056927 | 14 / 21 / 1 |
| Exchange distant history | +0.0061924 [+0.0019750, +0.0116304] | +0.0101222 | +0.0058351 | 19 / 17 / 0 |
| Uncapped | -0.0020898 [-0.0047818, -0.0001446] | -0.0037798 | -0.0019361 | 17 / 18 / 1 |
| Full posterior | +0.0010683 [-0.0024562, +0.0041009] | -0.0003032 | +0.0011930 | 27 / 8 / 1 |
| Earlier eight-token rule | +0.0042580 [+0.0009782, +0.0086124] | +0.0070613 | +0.0040032 | 13 / 22 / 1 |

| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |
|---|---:|---:|---:|---:|---:|---:|
| Component floor | 3.1687238 | 3.1747738 | 3.1749162 | 0.1120538 | 0.1732307 | 0 |
| Cap alone | 3.1688365 | 3.1747738 | 3.1748854 | 0.1029705 | 0.1731836 | 0 |
| Half allowance | 3.1694149 | 3.1747738 | 3.1748328 | 0.0672743 | 0.1623867 | 0 |
| Uncapped | 3.1666341 | 3.1747738 | 3.1749235 | 0.3790914 | 4.1381823 | 17 |
| Full posterior | 3.1697922 | 3.1747738 | 3.1767208 | 1.7268324 | 7.5142609 | 57 |
| Near posterior | 3.1747738 | 3.1747738 | 3.1747738 | 0.0000000 | 0.0000000 | 0 |
| Earlier eight-token rule | 3.1729818 | 3.1747738 | 3.1747783 | 0.0115889 | 0.1270697 | 0 |

## Step 10,882 · 131K neural input

The sparse coefficient deficit exceeded the reporting tolerance on 2,692 of 18,432 intact targets. On 1,492 of those targets the reader could use the full posterior directly.

| Alternative | Difference [95% CI] | English | Math | + / − / tied |
|---|---:|---:|---:|---:|
| Near posterior | +0.0059063 [+0.0017896, +0.0112740] | +0.0098639 | +0.0055465 | 14 / 21 / 1 |
| Half allowance | +0.0006439 [+0.0001167, +0.0012782] | +0.0010323 | +0.0006086 | 13 / 22 / 1 |
| Cap alone | +0.0001060 [-0.0000502, +0.0002672] | +0.0003542 | +0.0000834 | 15 / 20 / 1 |
| Remove distant history | +0.0059063 [+0.0017896, +0.0112740] | +0.0098639 | +0.0055465 | 14 / 21 / 1 |
| Exchange distant history | +0.0060495 [+0.0019452, +0.0114074] | +0.0100025 | +0.0056901 | 19 / 17 / 0 |
| Uncapped | -0.0019133 [-0.0042453, -0.0001554] | -0.0039771 | -0.0017257 | 17 / 18 / 1 |
| Full posterior | +0.0012640 [-0.0019938, +0.0041584] | -0.0005068 | +0.0014250 | 27 / 8 / 1 |
| Earlier eight-token rule | +0.0041519 [+0.0008590, +0.0085078] | +0.0069535 | +0.0038972 | 13 / 22 / 1 |

| Policy | Intact NLL | Truncated NLL | Exchanged NLL | Mean worst span | Largest span | Over limit |
|---|---:|---:|---:|---:|---:|---:|
| Component floor | 3.1730089 | 3.1789152 | 3.1790584 | 0.1122304 | 0.1732294 | 0 |
| Cap alone | 3.1731149 | 3.1789152 | 3.1790288 | 0.1034562 | 0.1731835 | 0 |
| Half allowance | 3.1736529 | 3.1789152 | 3.1789759 | 0.0676045 | 0.1624056 | 0 |
| Uncapped | 3.1710956 | 3.1789152 | 3.1790649 | 0.3799011 | 4.1408453 | 18 |
| Full posterior | 3.1742730 | 3.1789152 | 3.1808711 | 1.7387377 | 7.5125621 | 57 |
| Near posterior | 3.1789152 | 3.1789152 | 3.1789152 | 0.0000000 | 0.0000000 | 0 |
| Earlier eight-token rule | 3.1771608 | 3.1789152 | 3.1789197 | 0.0115889 | 0.1270697 | 0 |

The training sample includes three English and 33 math reciprocal pairs. Math dominates these estimates. All estimates condition on training seed 42 and use 10,000 paired draws within domain. The interval limit protects against cumulative increases relative to B, the near posterior, within a single continuous history. It does not guarantee lower mean NLL or correct generation.

Aggregate SHA-256 [`74d88313054d2ba8373b6b3b1ae8fb119eb2e66914b60e56e20f82310a20bc98`](training.json).
