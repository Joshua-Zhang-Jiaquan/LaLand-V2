# What would the unmeasured students have to achieve?

[Conditional bounds](TABLES.md) · [Measured timings](../stable_device/TABLES.md) · [Phase constraints](../state_corridor/TABLES.md)

The measured rate gives a minimum harmonic mean of 169,790 positions/s
for the other three 131K runs. This conditional bound uses the published
zero-overhead calendar. The all-width comparison remains unqualified.

```sh
python -BS -m state_mixed --arithmetic stable_device/arithmetic.json --sha256 0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668 --timing stable_device/timing.json --timing-sha256 dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0 | cmp - state_mixed/TABLES.md
```

Hold only D2 at 131K to its generated, synchronized rate. This leaves P1,
P2 and D1 at 131K and all four at 262K. Each student needs 2³⁰ positions
at each width. The diagnostic covers just 100 measured updates on one
allocation. It earns no credit and establishes no real-data or 262K rate.

## Conditional arithmetic

Use the [frozen finalist room](../state_corridor/README.md) of 50,692
eight-card worker seconds. An H100-hour buys 450 such seconds. Call the
budget B, work per width N and the D2 rate d. With zero overhead, the other
three 131K rates must average at least 3N / (B − N/d − 18,045). The last
262K opening requires all 131K training complete, a 300-minute hold and
45 seconds of slack. This bound allows pauses.

The seven remaining stages must average at least 7N / (B − N/d) by bill
alone. With other 131K students at x, the four 262K rates must average at
least 4N / (B − N/d − 3N/x). The 262K-only floor takes x to infinity.
These are separate harmonic-mean bounds. The illustrative case uses the
same inequalities with fixed seconds removed and variable work weights
including 5% overhead, replay and tracing as in the [cost model](../state_corridor/README.md).
It assumes one rate throughout each student-width stage.

## Uninterrupted bookings

The four intervals per student have 120, 392, 120 and 136 updates.
Use 180- and 300-minute openings. For continuations hold the larger of
modeled duration and 20 minutes plus 1.05 times optimizer minutes, rounded
up. Check the preferred upper window and 48-hour limit. The hold columns
find the smallest common integer speed for the free stages with ideal
staggering. Any lower ceiling also fails since bills and minimum holds
decrease with speed. No fit means no finite common speed under that model.

To minimize the peak, fill the order backwards. Among eligible chain ends,
choose the interval with the smallest hold minus charge. Moving it last
preserves precedence. Its new peak is the total bill plus that surplus and
slack, at most the previous last peak. Other intervals move earlier or
stay put. Repeat on the remaining chains. This assumes immediate closure
before each new booking. The implementation matches the uniform thresholds
from [admission](../state_admission/TABLES.md) and [corridor](../state_corridor/TABLES.md).

Separately suppose all rates start at d. Reaching r needs a time reduction
of 1 − d/r when r exceeds d. The backward-only sensitivity removes backward
events on every rank, recomputing maxima on warmup updates 9–16. Its ceiling
assumes every other duration stays fixed and the same fraction persists in
updates 21–120. It cannot forecast synchronization changes. The other
three widths, 500-hour credit floor and live budget still require review.

## Reproduction

From `experiments/icml2027` use the same witnessed public envelopes as
[the diagnostic checker](../diagnostic_summary/table.py). The CLI verifies
both file digests, arithmetic acceptance, the timing checks and the warmup
sensitivity. The private link between the two captures relies on release
review. Supply the final reviewed timing digest in `TIMING_SHA`.

```sh
python -BS -m unittest discover -s state_mixed/tests -v
python -BS -m state_mixed --arithmetic stable_device/arithmetic.json \
  --sha256 0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668 \
  --timing stable_device/timing.json --timing-sha256 "$TIMING_SHA"
```
