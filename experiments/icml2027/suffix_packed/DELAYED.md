# Defer duplicate filtering until the next query

January 1, 2027. This is a follow-up to the frozen [first packed comparison](DESIGN.md) at commit `9aff296`. Its aggregate SHA-256 is `a275dc9aa72f62304911d26f06f99a1af07f09c8276139a0072adac11c67489a`. On the doubled stream at 524,288 positions the packed array saved 71.43% of storage and the median online CPU ratio was about 1.09. The first packed version walked a bucket on every insertion to remove a fourth older match.

## Intervention and risk

Make one source change for the new build. Remove the call to `trim(distance, hash, key)` from the pinned [C++ index](index.hpp). Leave head removal, age checks, exact comparisons and output order intact. Verify the generated header before compiling. There are no additional fields or allocations. Append no longer traverses a chain. Lookup still stops after the fourth exact match. Under collisions a rare query can now walk many posts of an unrelated repeated key. In the eager version such a key occupies at most four posts.

For the same generated streams and widths as before, compare the new path directly to the original **28-byte native** implementation in fresh pairs. Use the same code, clocks, order, inclusion, output validation and primary criterion as the first study. All eight paired online process CPU ratios must be below one on the doubled 524,288 case for a positive timing decision. Present the entire prior study alongside this one. The two packed variants were measured at different times, so the change between them is descriptive.

## Predictable worst case

Additionally force all keys into one bucket. Fill an entire history with zeros except for the four most recent IDs, all ones. Compare all three algorithms at each of the same six widths. No successor of the current suffix has occurred. A counted check must establish one visit per retained node. The original sees four distinct keys. The eager packed variant sees four instances of the all-zero key and one each of the three keys that straddle the transition. The delayed variant walks H − 4 positions. Compare the output with a direct scan. Repeat with a suffix of four zeros to verify that the delayed algorithm stops at four matches on the frequent key. These are operation counts on a deliberately degenerate address mapping. They do not estimate the frequency or latency of such events in deployment.

## Reuse

Rerun direct-scan tests, the C++ bounds checks and the full generated-prefix comparison with the delayed variant. Reject changes to any prior file or reference digest. Use the same C ABI and explicit path loading with separate immutable build folders. No evidence from the sealed set or new scoring data. Retain the original implementation in all running and official neural comparisons.
