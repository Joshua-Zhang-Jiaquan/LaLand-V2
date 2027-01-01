# Do the same cards stay busier?

Use one verified [width_activity](../width_activity/README.md) profile at a time.
The extractor reuses its clock windows and eight-card acceptance rule. It requires
all 99 post-warmup updates outside evaluation, at least one accepted poll in each,
and agreement with the public sensor digest, accepted counts, profile and summaries.
All eight readings must fall in the same update within 100 ms. They are asynchronous,
so “all below 50%” means within one accepted poll.

## Reproduce

Run from `experiments/icml2027`. The first command uses synthetic inputs. The second
requires an authenticated offline training snapshot with an absolute root. The
last command checks the aggregate against public files alone.

```sh
python -BS -m unittest discover -s card_activity/tests -v
python -BS -m card_activity --root "$SNAPSHOT" --arm F2 --width 131072 > "$SUMMARY"
python -BS -m card_activity --verify "$SUMMARY" | cmp - "$SUMMARY"
```

Choose F1, F2, H1 or H2 and 131072, 262144 or 524288 once the corresponding
public comparison exists. Both modes check the source bytes in
`width_activity/evidence/ARM-WIDTH.json`. Supply `--sha256` to require an independent
pin of that comparison. Changing its bytes invalidates an existing summary.
Offline checks verify the source, bounds, published means and decomposition
arithmetic. Reproducing the new joint moments and low-poll count requires the
private replay. The aggregate contains no sensor rows, timestamps or private paths.

## Interpretation

For reading x at poll t in update u on monitor index c, assign weight
1/(99 × polls in u × 8). Let m be the overall weighted mean, a the whole-profile
mean for c and b the mean across all cards in t. For busy percentage and power
independently, the weighted sums of squares obey

    E[(x − m)²] = E[(a − m)²] + E[(b − m)²] + E[(x − a − b + m)²].

The three components are persistent card differences, common changes over time
and remaining card-by-poll scatter. Full card coverage makes these terms
orthogonal. The JSON records exact first and second moments as numerator and
denominator pairs using the parsed readings' decimal representations. Variances
use squared percentage points or squared watts. Shares are null at zero variance.
The range of whole-profile card means can be far smaller than the mean spread
within a poll. Low-poll frequency gives each update equal weight, even with
uneven polling. The unweighted count appears separately in `exact.low_polls`.

Card indices are meaningful within one profile. Monitor averaging, skew and
sampling gaps can affect every component. These summaries cannot identify
worker assignments, causes of stalls or useful FLOP efficiency.

## Verified measurements

[Paired profiles](TABLES.md) · [Independent receipt list](pins.json)

Use `python -BS -m card_activity.table | cmp - card_activity/TABLES.md` to reproduce the table without private monitor files. The source check verifies the profile and aggregate against their recorded hashes. Only the original monitor replay can establish the new joint moments. We ran each extraction twice and compared the outputs byte for byte.

The first flat reader has eight different mean busy levels spanning only 2.39 percentage points at 524K. In individual polls the average range is 44.79 points. Long-lived differences between card means explain 0.128% of the measured variance. This gives little support to shifting work based on average device activity. The next timing experiment should align eight rank timelines with recomputation, model kernels, CPU dispatch, and collective calls. Treat a busy GPU as active for the monitor's observation interval only.
