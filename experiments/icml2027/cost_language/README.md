# Does the second read earn its training cost?

[Design](DESIGN.md) · [Clock and endpoint tables](TABLES.md) · [Matched checkpoint comparisons](../cycle_four_findings/EVIDENCE.md)

The second read improves ordinary language loss for the flat model in the first comparison. The size of this improvement depends on the treatment of training time. The hierarchical combination performs worse on this panel. Neither comparison establishes that the second read helps with distant inputs.

## First comparison at step 9,600

The corrected flat reader F2 used 53.838 aggregate H100 hours in optimizer updates, 1.20% more than F1 at equal positions. F1 crossed that budget between steps 9,600 and 9,728. Linear interpolation puts 16.0% weight on its later observation. The estimated F1 minus F2 16K loss difference is **+0.011553 nats per token**, with a paired 95% interval of [0.003670, 0.019144]. Including recorded trainer overhead gives +0.011866 [0.004048, 0.019367].

The actual observed F1 comparisons give +0.012848 [0.005118, 0.020299] at the earlier step and +0.004774 [−0.005498, 0.015115] at the later one. The second interval crosses zero. Interpolation therefore supports an estimated gain, while sensitivity to the observed endpoints warrants caution. The optimizer-time estimate of the additional improvement at 16K over 4K is +0.000391 [−0.001373, 0.002159].

For H1 minus H2 the optimizer-time estimate is −0.068616 [−0.078059, −0.059225]. H2 loses at both observed endpoints. The flat and hierarchical variants have different architectures. These within-family contrasts do not identify why the effect differs.

## Repeat at step 10,240

The same trained F2 uses 73.878 optimizer H100-hours, 1.10% above F1 at the same positions. At equal optimizer time its estimated 16K advantage is **0.011987** [0.004530, 0.019453] nats per target. Using trainer time gives 0.012916 [0.005684, 0.020190]. The second observed F1 endpoint at 10,368 gives 0.007640 [−0.003570, 0.018697] against the fixed 10,240 F2. The interval spans zero, so neither clock meets the two-endpoint criterion. The optimizer-time change in the 16K versus 4K benefit remains uncertain at 0.000439 [−0.001306, 0.002235].

The estimated H1 minus H2 difference at equal optimizer time is −0.086774 [−0.098714, −0.075246]. Both observed H1 endpoints favor H1. These are development estimates for the same seed and data order across all readers.

The [10,240 record](evidence/step-10240.json) was reproduced twice. A wording change to the output of the upstream clock check changed its code digest. Two fresh 9,600 reads agreed with every earlier field except that digest. Both tables now use the same verified implementation.

## Primary result at step 10,752

The [last prespecified estimate](evidence/step-10752.json) uses the step 10,880 observation for the later side of the time comparison. At matched cumulative optimizer cost F2 lowered estimated 16K development NLL by **0.014917 nats per target** [0.007650, 0.022054]. It used 89.873 optimizer H100-hours, 1.01% more than F1 at the same positions. F1 reached that time 22.6% of the way between the observed clocks at 10,752 and 10,880. Interpolation using recorded trainer time gives +0.017366 [0.010076, 0.024536].

The observed F1 comparison at the same positions gives +0.018113 [0.010698, 0.025333]. Against the same F2 checkpoint, the later F1 comparison gives +0.003964 [−0.006719, 0.014344]. The estimated gain passes the [interpolation criterion](DESIGN.md) and misses the two-endpoint criterion, as at both earlier observations. At matched optimizer time the additional 16K benefit relative to 4K is +0.001397 [−0.000305, +0.003086]. These data support a modest ordinary language gain for this flat model. They leave the value of additional history open.

H2 used 1.77% more optimizer time than H1 at equal positions and had higher loss. H1 minus H2 at equal optimizer time was −0.094026 [−0.108138, −0.080243]. Both actual H1 observations favor the single-read control. The [131K extension](../wide_clock/DESIGN.md) fixes different observations and does not combine the two training stages.

## Scope and reproduction

The reader trains on 65K inputs. This analysis scores the same 256 ordinary development documents, 64 per domain, at 4K and 16K. The intervals condition on seed 42, these clocks and the interpolation model. The clock ends at the recorded update in each trajectory. Additional validation, queueing, inference and other expenses may change end-to-end costs.

The [step 9,600 aggregate](evidence/step-9600.json) was reconstructed twice from the cumulative training logs and frozen development observations. Step 10,752 is the primary endpoint. A missing bracket stays missing. No checkpoint is selected using an interpolation.

Run from `experiments/icml2027` with one CPU thread. The first command uses only the published aggregates. The second requires the original read-only development and timing store, including the following checkpoint.

```sh
python -BS cost_language/render.py | cmp - cost_language/TABLES.md
python -B -m cost_language.run --root "$ROUND_FOUR" --step 9600 \
  | cmp - cost_language/evidence/step-9600.json
```

A review found that a slower control might take more than one reporting interval to reach the same cost. The reader now extends the search in consecutive 128-update intervals using only the clocks until every observed comparison is bracketed or the available data end. It preserves the equal-position comparison when a time estimate is unavailable and distinguishes a pending report, a time before the first observation and exhaustion of the stage. The step 9,600 replay with that change reproduced every data field. Only the code digest changed.
