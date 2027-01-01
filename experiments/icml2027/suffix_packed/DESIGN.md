# Can one word per token preserve the exact continuation rule?

**Design fixed January 1, 2027 before implementation or measurement.** The [two prediction paths](../short_time_262/TABLES.md) retained the same continuation index. Cutting neural prefill left 44,223,120 bytes in Python index containers, excluding integer objects. An existing [C++ implementation](../suffix_native/README.md) uses 28 bytes per position plus a fixed object. We will compare it with a single 64-bit word per position. No language-score search, model changes or hardware allocation.

## Invariants

* Use horizons of 16 through 524,288 clean tokens and integer IDs from 0 through 262,143. This includes Nex text and all padded vocabulary IDs used by this pilot. Counters use 64-bit absolute positions. The broader native interface remains available outside this range.
* Each slot stores an 18-bit ID, a 19-bit backward distance within its hash bucket, the 20-bit head of the bucket numbered by that slot, and a seven-bit tag. Zero encodes an absent head or distance. Store bucket heads as slot index plus one. The head field is independent of the token fields at the same address.
* Bucket and tag only narrow the search. Compare all four IDs before accepting an occurrence. Retain the four most recent observed successors per exact key even under collisions. The output order, absolute position, ID and contiguous extension up to 16 must match the [original rule](../suffix_cache/index.py). Trim links to the fourth older occurrence when appending a fifth. Pruning cannot make an older entry eligible again.
* Expire the oldest visible key before overwriting its first token. Remove its head if needed. Ignore tail links when cumulative age crosses the crop. Check age before accessing a linked word. This includes histories much longer than the horizon.
* No accessed future ID, additional record allocation, probabilistic drop, forced answer or model parameter. Preserve lookup before observing the next ID. Repeated lookups without an intervening append must be identical.

## Checks and measurement

Use generated histories only. Compare with direct scans and the existing native policy. Include opposite vocabulary ends, constant input, overlapping runs, non-power-of-two horizons, a forced single bucket, repeated wraps and a horizon of 524,288. Verify every candidate on both fill and streaming histories outside the timed region. Check invalid input and C++ bounds. Distinguish the fixed array and object from allocator overhead, input vectors, stacks and process peaks.

Measure 4,096, 16,384, 65,536, 131,072, 262,144 and 524,288. Keep the [native streams](../suffix_native/benchmark.cpp) and generator seed. Uniform draws use the 248,070-ID text vocabulary. Doubled streams repeat each group of 32 IDs. Cyclic streams repeat a period of 257. Fill H tokens and process max(H, 65,536) online lookups and appends. Exclude construction, input generation and untimed validation. Use one warmup pair and eight measured pairs per setting, alternating first path. Include every measured trial. Require identical candidate counts and output fingerprints during timed runs.

Report median paired process CPU time ratios of packed to existing native for fill and for the online phase. Report ranges and wall time separately. Primary is online time at 524,288 on the doubled stream. Require exact parity and at least 50% less array storage for a storage improvement. Call online CPU time lower on the primary only if all measured ratios are below one. Report every slowdown. Performance on these streams cannot establish a gain on a GPU, downstream language quality or generated text. Collisions can make lookup and insertion linear in the horizon in the worst case.
