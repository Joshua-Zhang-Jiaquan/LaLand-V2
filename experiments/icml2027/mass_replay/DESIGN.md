# Repair selected background reads when little mass remains

This CPU study follows the [grouped positive reader](../positive_tile/README.md). Full positive exclusion cost about twice as much as the native operator on the timed cuts. The native operator can lose a small background even when all of its mass coordinates are positive.

Use the original surviving subtraction, exact K/V, counts and recurrence on every cut. At boundary `p`, the original matrix before subtraction already omits the latest page. Call its last column `m`. Let `r` be the corresponding residual mass after subtracting the two older contributions. Where at least one page should remain, rebuild the whole query by positive exclusion when **any** head and feature satisfies `r <= m / 16`. Where no page remains, return an exact zero background. Use the batched reader with 16 pages per chunk and 32 queries per tile. Keep the independent exact K/V path. The decision is detached.

The fixed ratio represents a four-bit reduction in the scale of the mass. This heuristic does not bound the error. A signed numerator may cancel with a substantial denominator. Both the condition and the choice of the fallback follow observation of earlier stress cases. No parameter search, task data, held-out queries or training changes are part of this study.

Defer building summaries until a cut contains a flagged query. Catch up from all borrowed cuts since the previous repair. Append every cut to the auxiliary tree at most once. This can make the first repair expensive. Count summary input pages, auxiliary calls and repaired queries separately. A single distant address can require a complete prefix build. Count the retained state of the native path too.

Before drawing conclusions, compare the following.

* Replay the established 47 stress cases versus independent FP64 exclusion. Report the alarm rate, relative errors and final mixed output and first gradients. Check both multi-cut and single-cut gradients on separately generated cases. Include a signed-value failure.
* Run two single-thread CPU timing passes on the same page counts, cuts, gates and address families as the grouped reader. Compare native, always-positive and adaptive using the same generated loss and first backward. Use medians of complete updates and retain each trial. Add an explicit contrast workload and record the cost of rebuilding a delayed prefix. Include validation and routing overhead internal to each operator.
* Keep the numerical result, the speed result and the limitations separate. No choice of threshold or model configuration follows automatically. Hardware qualification and any integration into training require a separate review.

## Timing and comparison details

One head has width 64. Each experimental arm receives the same inputs and generated loss. Time all six permutations of native, batched positive and adaptive after an untimed pass per treatment. Measure forward and first derivative with the process CPU clock. Compute median total time within each case, then the median ratio between matching cases. Treat the repeats as descriptive measurements. Keep the 24 standard cases separate from the two stress schedules at each page count and cut.

The contrast schedules select page zero alone in addition to recency. Give it write weight 1, set all other weights to 2⁻¹³ and use forget factor 1 − 2⁻¹⁰. Select the strong page only at the final query for delayed repair, or at all boundaries of four pages and above for frequent repair. Record an error if any selected query in these two schedules misses the threshold. Require exact K/V, validity and token count agreement in every case. Require relative state L2 and maximum input-gradient L2 against the batched reader below 2e−4 on the adaptive path and on the ordinary native cases. Retain larger native errors for the intended high-contrast stresses.

These timings cover an operator with preselected addresses. Report storage of tensors saved for backward outside the supplied inputs and returned outputs. That quantity omits the live Python queue, native carries outside the graph, transient workspaces and optimizer. The test ends each stream before backward. The timing does include queue management, catches up on every deferred cut when the alarm first fires, and repeats native validation on the adaptive path. The auxiliary tree can duplicate storage and needs its own accounting before any use with long streams.

## First timing attempt

The first attempt stopped in case 16 after 15 complete cases. The 256-page generator from the prior study draws post-gate write weights uniformly. Three of 32,768 weights were positive but below the learned model's floor of 0.0001. The minimum was about 0.00001848. An over-restrictive check rejected this input. The synthetic reader now accepts every positive FP32 weight up to one, as required by the original log-space coefficient calculation. Zero is still rejected. The original inputs are unchanged for all arms, as are the learned gates, decision threshold and output checks. Both full timing runs restart at case one. No partial measurements enter the report.
