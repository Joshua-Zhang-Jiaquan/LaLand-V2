# Would a three-student comparison fit?

Eight H100s per student, 10B positions each. Hours are H100-hours. Rates are positions/s per eight-card worker. [Assumptions and scope](README.md).

At 57,000 positions/s for each 524K opening, the illustrative three-student upper bound is **492.778 credited hours** against a 500-hour floor. The model allows the final eight updates to run at another speed. Changing only screen overhead would require at most 70.038 fixed minutes per student on average, down from 89.

## Public balances through the component study

Screen 327.1733, finalist 112.6489, reserve 523.0956. Campaign room is 4,768.8800 after retaining QR7 transfer holds of 1,530.6667 once. Diagnosis has 445.6467 left. Both graph studies at their limits would use 20 of diagnosis and campaign room, with no change to these training pools.

## Necessary rates and uninterrupted bookings

Screen mean uses a relaxed overhead multiplier. The 131K column allows all earlier 262K costs to vanish before the last 300-minute booking. Bills and fit columns use a common rate within the indicated pool. Whole-round maximum is the upper bound on the harmonic mean imposed by the optimizer floor, rounded down.

| Cost | Roster | Screen mean | Screen fit | 131K | Middle bills | Middle fit | Round max |
|---|---|---:|---:|---:|---:|---:|---:|
| Ideal | P1/P2 | 92,086 | 93,596 | 65,779 | 84,727 | 87,540 | 88,888 |
| Ideal | P1/P2/D2 | 138,129 | 140,018 | 98,669 | 127,091 | 130,994 | 133,333 |
| Ideal | P1/P2/D1/D2 | 184,171 | 186,454 | 131,558 | 169,454 | 177,809 | 177,777 |
| Illustrative | P1/P2 | 104,275 | 104,459 | 76,624 | 106,070 | 106,209 | 88,888 |
| Illustrative | P1/P2/D2 | 162,779 | 163,059 | 120,779 | 174,077 | 174,397 | 133,333 |
| Illustrative | P1/P2/D1/D2 | 226,246 | 226,634 | 169,663 | 256,212 | 256,554 | 177,777 |
| Higher | P1/P2 | 123,424 | 123,593 | 91,998 | 138,247 | 138,419 | 88,888 |
| Higher | P1/P2/D2 | 201,811 | 202,083 | 153,627 | 258,692 | 259,246 | 133,333 |
| Higher | P1/P2/D1/D2 | 295,717 | 296,119 | 231,001 | 458,362 | 460,514 | 177,777 |

## Fix D2 only at 131K

Earlier generated D2 control sensitivity at **78,518.1230**. Assume that rate holds for all 512 D2 updates at this width. Other 131K gives a necessary peer rate. The last two columns apply one rate to all remaining 131K and 262K stages. These are conditional thresholds. No new student timing enters the calculation.

| Cost | Roster | Other 131K | Remaining bills | Remaining fit |
|---|---|---:|---:|---:|
| Ideal | P1/P2/D2 | 113,193 | 145,034 | 166,252 |
| Ideal | P1/P2/D1/D2 | 169,790 | 203,048 | 249,378 |
| Illustrative | P1/P2/D2 | 165,250 | 229,578 | 279,631 |
| Illustrative | P1/P2/D1/D2 | 276,747 | 377,452 | 518,796 |
| Higher | P1/P2/D2 | 294,466 | 475,607 | 721,101 |
| Higher | P1/P2/D1/D2 | 655,010 | 1,464,428 | 11,072,963 |

## Upper limits on genuine credit

The first two caps and 524K requirement are hours. Opening and profile bounds are rates. The last columns compare total hours at a 57K opening with the earlier relaxed screen and with fixed screen costs and replay. An opening minimum above the profile maximum rules out the model.

| Cost | Students | Screen cap | Middle cap | 524K needed | Opening min | With 10% margin | 524K mean max | Profile max | 57K relaxed | 57K counted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ideal | 2 | 327.173 | 112.649 | 60.178 | 32,897 | 36,187 | 79,301 | 101,885 | 538.045 | 538.045 |
| Ideal | 3 | 327.173 | 112.649 | 60.178 | 32,897 | 36,187 | 118,952 | 175,779 | 587.157 | 587.157 |
| Ideal | 4 | 327.173 | 112.649 | 60.178 | 32,897 | 36,187 | 158,602 | 271,329 | 636.269 | 636.269 |
| Illustrative | 2 | 288.927 | 91.096 | 119.977 | 37,494 | 41,453 | 39,775 | 41,316 | 490.615 | 467.949 |
| Illustrative | 3 | 277.628 | 83.261 | 139.111 | 37,494 | 41,453 | 51,457 | 53,971 | 526.743 | 492.778 |
| Illustrative | 4 | 266.329 | 75.426 | 158.245 | 37,494 | 41,453 | 60,313 | 63,638 | 562.871 | 517.607 |
| Higher | 2 | 244.102 | 69.820 | 186.078 | 43,033 | 47,833 | 25,646 | 25,450 | 436.427 | 396.031 |
| Higher | 3 | 223.932 | 55.968 | 220.100 | 43,033 | 47,833 | 32,522 | 32,204 | 463.630 | 403.064 |
| Higher | 4 | 203.762 | 42.117 | 254.121 | 43,033 | 47,833 | 37,558 | 37,102 | 490.833 | 410.097 |

The bounds are separate. Clearing one cannot establish joint feasibility, quality or approval. Reduced rosters require prospective review.
