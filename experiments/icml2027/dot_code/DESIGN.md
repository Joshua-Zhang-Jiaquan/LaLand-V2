# Can a short code preserve each earlier event?

[Earlier key study](../archive_report/README.md) · [Code and checks](README.md) · [Storage and work](BUDGET.md)

## Question

The grouped archive reduced storage but missed its loss tolerance by
a wide margin. Each group used one dot product for 32 events. Here
every old event retains a separate address at nearly the same payload
per event. The primary **C2** code uses two bits for each of 160
directions. It is fixed before scoring this intervention. The choice
balances projection width against the number of values per direction.
No rate will replace it based on these results.

This is another study on the same 64 development histories. Earlier
measurements on those histories motivated the design. The joint
intervals describe the prespecified family below on this reused panel.
Confirmation, controller evaluation and scale transfer stay closed.

## Learn one map from training prompts

Use the flat F2 checkpoint at step 11,778 and exactly the 192 fitting
sequences of [the earlier bounded reader](../sketch_trial/README.md).
For each 16,384-position pre-emission state tape take rows
`63 + 126 j` for j from 0 through 127, in order. The 24,576 rows end
within the initial 16,128 positions. No suffix labels, teacher scores,
training-validation histories or development scores enter the fit.

1. Expand BF16 values to FP32. Center in FP64, take the eigenvectors
   of the population covariance in descending order and orient each
   so its first largest absolute entry is positive. Keep the mean and
   directions in FP32. Use a single CPU thread, repeat the fit on
   the same input and require byte equality of the stored parameters.
   Reject a degenerate 320th direction. Bind the input and all four
   books before loading any new development predictions.
2. For bit count b in {1, 2, 4, 8}, retain d = 320 / b coordinates.
   Project each centered key in FP64 with the stored parameters and
   round the result once to FP32. Fit 2^b marginal bins per coordinate.
   Each cut is the FP32 midpoint between the two ordered observations
   at the corresponding equal-count boundary, with FP64 arithmetic.
   Break ties toward the lower code. Use each nonempty bin's FP32 mean.
   Empty bins take the upper edge, repeating the final edge if needed.
3. Pack each event separately, low bits first. Keep the same one-byte
   write surprise as Q. No earlier word, assignment or code depends
   on a subsequent request. The T intervention happens only after
   the old portion of the history closes.

For a query q, mean m, individual axis u and reconstruction value c,
the score is `(q·m + sum((q·u)c)) / 640`. Use FP64 intermediates and
an FP32 score. For each of 40 bytes tabulate the sum for all 256 byte
values. A read gathers 40 terms per old event. A scaled control A
multiplies the centered term only by
`sqrt(sum(v_j²) / sum(v_j w_j))`, where v and w are the population
variances of the projected and quantized training coordinates. This
matches a diagonal second moment under independent draws from the fit.
It may misestimate similarities between real queries and distant keys.

## Compare aligned histories

Retain the 4,096-position neural pass, 16,384-position word history,
fixed contextual head, local opportunity calculation, write labels
and greedy rule from [the Q arm](../archive_read/DESIGN.md). The
12,288 older keys come from the original aligned pass. Keep the accepted
IDs and final 256 teacher-forced positions identical across the 13 arms.
Reuse the verified RL, RA, R16, Q, Cluster and ClusterAll observations
after authenticating both upstream records. In particular, RA and
ClusterAll use older opportunity estimates, and R16 also changes the
neural input. Q and Cluster isolate the effect of changing the dot
products at fixed opportunity width.

C1, C2, C4 and C8 use their indicated bit counts. T rotates only the C2
key codes by 6,144 earlier positions. Z retains all 160 unquantized
FP32 projected values. A rescales C2. No new arm receives original
old keys after encoding. The read still visits every earlier event.

Check all 64 histories and seven edits twice against the archived inputs.
On the first history, independently expand the codes into 640-dimensional
keys outside prediction and compare every older score to a direct dense
product, maximum absolute error 0.000002. Verify the Q confidence bytes,
the local score suffix and exact T and A relationships. For edited
suffix offsets 0, 15, 16, 31, 32, 123 and 255 check the predictive
distribution through the changed position, before accepting the edit.
Require identical support and discrete decisions and absolute log
probability error at most 0.00002. Stop on missing, changed or nonfinite
inputs. Independently reproduce the paired estimates.

## One joint loss family

Use the [paired procedure](../width_trial/DESIGN.md) with 20,000
stratified resamples, seed 177313, PCG64, 16 whole histories per domain.
Report simultaneous and pointwise 95% intervals. Positive values favor
the right arm. Include greedy hits, corrections, regressions, document
wins and the four retrospective recurrence groups from the prior study.

| Row | Left minus right | Question |
|---:|---|---|
| 1 | RL − C2 | Do the older codes add value? |
| 2 | C2 − RA | Primary gap to the full aligned archive |
| 3 | C2 − Q | Cost of coding at fixed opportunity width |
| 4 | Cluster − C2 | Individual addresses versus grouping |
| 5 | ClusterAll − C2 | Comparison to the prior primary path |
| 6 | T − C2 | Importance of aligning codes and events |
| 7 | C2 − Z | Cost of quantizing the retained coordinates |
| 8 | Z − Q | Cost of truncating the projection |
| 9 | C1 − C2 | More directions with fewer levels |
| 10 | C4 − C2 | Fewer directions with more levels |
| 11 | C8 − C2 | Narrowest projection with 256 levels |
| 12 | C2 − A | Effect of the moment correction |
| 13 | C2 − R16 | Gap to the longer neural pass |

Use unrounded joint bounds, excluding descriptive constants. **Improvement**
requires a mean of at least 0.010 and a positive lower bound on row 1.
**Retention** requires the upper bound on row 2 below 0.020. The
**address** check applies the same tolerance to row 3. **Organization**
requires means of at least 0.005 and positive lower bounds on both rows
4 and 5. **Alignment** requires a mean of at least 0.005 and a positive
lower bound on row 6. Require all five to prioritize C2 for an independent
replication. Otherwise retain Q for quality comparisons and treat the
other bit rates as diagnostics.

The codebook adds a shared storage cost, and table reads and encoding
require work. This study cannot establish latency, bounded history,
factual recall, generation quality or performance beyond 16K.
