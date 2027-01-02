# MAIN-BOUNDEDCPU optional paired implementation check

Complete and freeze the [registered reader timing](../sketch_clock/DESIGN.md) first.
Keep the primary results intact. This separate descriptive comparison uses the
same first 16 F2 development requests, four per domain in the original order.
No choice of fit, target, policy or document may depend on its results.

## Four implementations and two policies

| Name | Projection | Single-row features |
|---|---|---|
| original | registered | registered |
| projection | guarded | registered |
| features | registered | native packing |
| both | guarded | native packing |

Time S and R once each for each implementation on every document. S is
one external search. R performs S once, then uses feedback for the second
external search. The F2 network and trained pointer which produced the
input trace are unchanged. Use one single-thread process. Warm all eight
cells on generated data first, discarding the clocks. Use the registered
timer, complete phase boundaries, fresh 16K index, fitted values and native
scores in every measured request.

Number documents from zero, with block b and domain d given by division and
remainder by four. Rotate the four implementation names in table order to
the left by (b + d) modulo four. Within implementation j in the original
table use S then R for even b + floor(d/2) + floor(j/2), and R then S
otherwise. Within each domain each implementation occupies each pair slot
once, and precedes with S on two documents. Globally every implementation
and policy combination occupies each of the eight slots twice. This procedure
balances position. It does not balance all possible predecessor effects.

## Identity checks

Require the authenticated frozen primary receipt and first 16 input bindings.
Keep the recorded row, suffix, pre-emission states, native trace, transform
and all four coefficients unchanged. Check dependency and adapter sources.
Audit each slot using the original transform and the independent batched
reference outside the request clock. Its 1e-12 tolerance applies only to
the batched floating-point comparison. The four serial arms for the same
policy must have identical typed array bytes, including signed zeros,
candidate hashes, scores and outcomes. S and the first stage of R must also
match exactly. Compare all guarded prompt and suffix codes and clipped FP64
coordinates against the original projection separately. Check sizes, calls
and timestamps. A failed check blocks the complete comparison.

Store only complete authenticated document records privately. Resume after
the last consecutive complete document with unchanged bindings, warming
again in a new process. No dropped slow cases or repeated completed slots.
The reducer accepts exactly 16 ordered records and all 128 requests.

## Descriptive comparison

Within each policy, compare projection, features and both against original,
then both against each single optimization. Report baseline divided by
candidate summed times, overall and within domains. Count wins and ties
per document and report milliseconds saved per request. For each clock
also compute the signed interaction in milliseconds per request as
original + both − projection − features. A positive value means the
combined saving is smaller than the sum of the individual savings.

Report process CPU, thread CPU and wall clocks separately, full phase sums,
calls, unresolved intervals, direction disagreements and array inventories.
Include all preparation and recording inside the registered timer. Exclude
compilation, generated warm-up, the independent audits and input binding.
Single-pass shared-host clocks describe reader overhead only. They cannot
establish model serving latency, long-context scaling, accuracy advantages
or a change to the registered primary study.
