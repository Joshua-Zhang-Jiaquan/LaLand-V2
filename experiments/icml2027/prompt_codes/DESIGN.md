# Can token history replace the expensive prompt pass?

[Previous end-to-end cost](../sketch_service/README.md) · [Empty local memory](../stream_keys/README.md) · [Original readout](../sketch_local/DESIGN.md)

The 4K reader benefits from placing each prompt word under a
64-bit address supplied by the neural model. Obtaining those addresses
requires a second way of processing the prompt. Starting with no
prompt keys was cheaper but also removed the local word counts and
changed the local lexical history. Here, vary **only the 3,840 prompt
codes** of the local index. Leave the active queries, counts and all
lexical postings intact.

Use the original two-read F2 at step 11,778 with seed 42, the same
4K cropped neural traces, frozen projection and the four
previously fitted L, S, F and R scoring heads. This protocol precedes
any measurements of the new codes on the fitting or evaluation
histories. The reference results on these histories are already known.

## From previous words to an address

Use the same 192 fitting histories as the S reader, exposing only
the first 16,128 tokens and pre-emission states of each history.
Use the established 640-to-64 [projection](../sketch_trial/projection.py)
with the fitted center and scale, clipped to ±4. These real-valued
vectors are the training targets. Fit no new language-model, scoring
or feedback weights.

Use one uint16 slot per vocabulary ID. Assign the 4,095 most frequent
observed IDs to slots 1 through 4,095, in decreasing frequency and
then increasing ID order. All remaining words share slot zero. Count
every fitting prompt token, even the final one.

Train three additive lookup tables in the order below. The respective
ranges of **previous** lags are 1, 2–4 and 5–16. For row t and range R,
the contribution is

```
sum(table[R, slot(word[t-j])] for j in R if t >= j) / (4096 * len(R))
```

All arrays start a new history at t = 0. Invalid lags contribute
zero with no change to the denominator. There is no intercept. For
each fitting stage, take the projected target minus the contributions
of all already fitted, quantized stages. For each slot, sum that
residual once for every eligible pair (t, j) mapped to that slot in
the new range. Divide by the number of such pairs plus eight. Clip
each coordinate to ±4, multiply by 4,096 and round to the nearest
integer with ties to even. Store signed 16-bit entries. This is a
sequence of regularized conditional means. Correlated lags can share
information, and the procedure need not minimize joint squared error.

Aggregate in FP64 in document and source-token order.
For the last stage, compute three times the residual so division
by three does not precede the sum. Specifically subtract the quantity
(three times the first code plus the sum of the available second
codes) divided by 4,096 from three times the clipped teacher.
Form FP64 residual prefix sums to collect terms per source and add
them to slots in source order. Divide this last total by three
times (pair count + eight) before clipping. This order resolved
two one-unit differences at exact half ties on generated dyadic
inputs. Both received an independent rational check. Other reduction
orders on real-valued inputs need not agree at rounding boundaries.

Future targets
are used only for fitting on the 192 training prompts. Freeze the
table and map after two independent fits give identical bytes. Verify
a direct fit on generated histories and every supplied document's
identity on every pass. Check the same source against the original
projection and the 192 fitting prompts. No suffix labels or evaluation
histories determine any table entry.

At inference, add integer table values from lags 1, 2–4 and 5–16
with per-lag multipliers 12, 4 and 1 respectively. These give the same
signs as the expression above. Set bit j when coordinate j is
nonnegative, with bit zero least significant. The first key is all
ones. The maximum absolute sum is 589,824, within signed int32. The
token at a position is **absent** from its own address.

## Verification before evaluation

Use 48 existing training-validation traces. Compute bit agreement
with the 16K teacher over the last 3,840 positions of each prompt.
Use only the corresponding 3,840 IDs, reindexed at zero, to predict
these codes. Report the single-lag and three-stage agreements with
no tuning or selection. The teacher has a longer history than the
input to the lookup tables. These numbers are diagnostics. Recompute
both and compare the entire code stream with a separate direct
integer implementation before development.

## Identical queries and positions

Use the same 64 ordinary development histories with 16 per domain.
Each has 16,128 prompt IDs followed by the same 256 accepted targets.
The 4K neural input starts at index 12,288. Local prompt code
generation starts there too and has no older halo. Global lexical
memory retains the full prompt. Reuse the pre-emission projection of
each of the final 256 active neural states for both the current query
and the key written on acceptance. Revised addresses never enter
memory. Use no neural prompt states in the inferred paths.

| Path | Local prompt code | Local policy |
|---|---|---|
| GL | None | Global lexical reader only |
| GS | Original neural | One lookup S |
| GR | Original neural | S then feedback lookup R |
| P1 | Last word only | S |
| PS | All three lag ranges | S |
| B | PS rotated left by 16 bits per code | S |
| PF | Same as PS | Second lookup with original query, F head |
| PR | Same as PS | Second lookup with revised query, R head |
| A | Same as PS | PF retrieval, R head |

Reproduce GL, GS and GR on the frozen neural inputs. In each local
path add the local policy's listed correction to GL and subtract
the local lexical correction. Clip at ±12 and normalize over the
candidate union and residual exactly as in the previous comparison.
The S policy offers up to 64 local postings. F and R add up to 32.
A and PR use the same R head. Compare all native-ranking controls
including the reserved competitor. Verify that the same second
query reproduces F postings. Check that the first 64 slots and local
lexical evidence agree where required. The bit rotation retains
within-prompt equality relationships but can change collisions with
active keys. It cannot establish semantic understanding.

Recompute the three-stage codes directly, require exact bit agreement
and record agreement with the original local neural prompt codes.
Check that the fixed 4K inputs and suffix labels are aligned to GL,
GS and GR. On the first history, change the current accepted token
and all available future observations at positions 0, 1, 31, 32,
125, 254 and 255. Include at least one such change on each remaining
history. Check exact discrete outputs and features through the
altered prediction inclusive, complete forecast distributions to
absolute tolerance 10⁻¹¹ and observed losses before it. Reproduce
all histories and paired results twice. Any alignment or numerical
failure blocks adoption.

## One paired family

Compute log loss in nats per target. Positive differences favor the
right-hand reader. Resample 16 whole histories per domain on the
same 20,000 paired draws, PCG64 seed 177313. Use the
[previous procedure](../width_trial/DESIGN.md) to obtain joint 95%
intervals across all nine effects with the maximum standardized
absolute centered deviation. Reproduce the calculation using
resampling counts. Constants cannot pass an interval test. Report
greedy hits, moves in correctness, four domain means and four
[previous-occurrence groups](../history_profile/README.md) assigned
after predictions. Use all 16,384 targets for each decision.

| Row | Difference | Question |
|---:|---|---|
| 1 | GL − PS | Do inferred prompt codes help the lexical baseline? |
| 2 | GS − PS | Does the replacement retain the neural S reader's quality? |
| 3 | P1 − PS | Does earlier token history help? |
| 4 | B − PS | Do the codes benefit from alignment to the active query? |
| 5 | PS − PF | What does the second fixed-address policy add? |
| 6 | PF − PR | Does revising the address help as a complete policy? |
| 7 | A − PR | Does it help with the scoring head fixed? |
| 8 | GL − PR | How does the revised policy compare with lexical lookup? |
| 9 | GR − PR | What does replacing the neural prompt cost with revision? |

Require the primary **PS** reader to improve on GL by at least
0.010 nats with a positive simultaneous lower limit and at least
as many correct predictions. Require the lower limit on row 2
to exceed −0.020. Only passing all three qualifies PS for a new
end-to-end timing trial. The other diagnostics do not change this
decision. Earlier lags help if row 3 has a positive lower limit.
Require row 4 to reach 0.005 with a positive lower limit for evidence
of alignment. For feedback, require rows 6 and 7 each to reach 0.002
with positive lower limits.

The new read-only tables take 2,069,004 bytes including the map.
They can be shared across requests. Record their cost separately
from index state and temporary space. No inference speed, independent
generalization, training advantage or long-range neural claim follows
from this offline study.
