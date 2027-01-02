# One accepted stream for the four-key gate and short backoff

Freeze this specification before implementing the index. This is a CPU representation experiment with generated IDs only. It leaves the [keyed predictor](../copy_path/__init__.py), [short-key posterior](../backoff_state/DESIGN.md) and all existing entry points unchanged.

## Semantics

Start with 4 through 524,032 accepted IDs in a one-dimensional NumPy `<u4` prefix. IDs are 0 through 248,069. Each append accepts one Python integer in that range, even if the preceding gate was closed. A reader permits at most 256 such arrivals. A failed append or reset preserves the accepted stream. A successful reset replaces the stream and its append budget.

At length n the posting at absolute position p has observed successor ID[p] and key ID[p−j : p]. Require p < n and p−j ≥ left. Compare the actual IDs to the last j visible IDs. Keep at most four **newest** positions, including overlapping keys and repeated successor IDs. For j = 4 emit (p, successor, length) and extend each match left up to 16 IDs, stopping at the crop. Leave longest-match selection to the caller. Only on a miss emit three lists for j = 1, 2, 3, each holding (p, successor). No target is supplied at lookup.

`lookup(left=0, short_left=None)` returns both the four-key result and the three short lists. They are empty on a gate hit. A common left edge crops the entire lookup. A separate, no earlier short edge keeps the intact gate when restricting only fallback. `short(left=0)` supplies the short lists alone for a donor whose gate is supplied by the recipient. Every lookup is repeatable before the next append.

## Representation and work

Let C = initial length + 256. Keep three uint32 words at each position, with 18 token bits, four 19-bit absolute predecessor positions and two spare bits. Position zero has no eligible posting and terminates every chain. The final legal position, 524,287, fits. Four disjoint head tables each contain floor(C / 4) uint32 positions. Total persistent array bytes are 12C + 16 floor(C / 4), at most 16C. That gives 64 KiB, 256 KiB and 8 MiB at capacities 4,096, 16,384 and 524,288. Report the control and result buffer separately. The caller owns its array and no prefix reference survives prefill.

Each insertion links at most four heads without walking any chain. Prefill costs linear work in C. Lookup hashes suffixes into bounded buckets, verifies complete keys on collisions and walks strictly decreasing positions. An ineligible position terminates that traversal. At worst a joint miss inspects the sum of max(0, n−left−j) over j = 1 to 4. A hit inspects only the four-key bucket and extends at most four matches by at most twelve extra symbols apiece. There is no constant worst-case lookup guarantee or speed claim.

## Checks

Use a fresh private C++17 build and a separate all-keys-collide build. Compare each selected result to a direct scan of only visible IDs, including the gate and cropped controls. Cover 4K and 16K capacities, all 256 arrivals, newest order, overlap, duplicates, long extensions, unrelated keys, concentrated streams, boundaries, invalid values, aliasing, reset and terminal lookups. Check the high link bits independently without running a standalone 524K sequence. No trained models, private streams, GPU measurements or timing selection.
