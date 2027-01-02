# Does the compact short-key index preserve the frozen development replay?

Register before running any substitution. This is a functional identity
test on the earlier [backoff study](../backoff_state/DESIGN.md). It adds
no observations, tuning, checkpoint decisions, neural calls or performance
measurements.

## Primary 524K check

Require byte identity with backoff_state/result.json, SHA-256
95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b.
Keep the original 11,778 F2 inputs, source pins, parent replay, scoring,
four-ID gate, statistics and numerical audits. Build [short_index](../short_index/DESIGN.md)
once in a fresh temporary directory. Use its default buckets. Bind the
lookup dependencies on private copies of the original functions. Leave
all module globals unchanged.

Process each of the 40 intact and 40 opening-exchanged histories independently.
Build both readers from the same 524,032 visible IDs. At each of 256 target
positions verify the cursors. On the 8,390 exact misses per view, compare
the complete ordered postings of the compact and NumPy indexes for all
three lengths. Also query the compact index directly at left edge 258,048
and compare to cropping the NumPy result by key start. Require each full
and cropped result to equal the independent visible-prefix scan. This
includes empty lists, overlaps and repeated IDs with their original absolute
positions. Supply the compact postings to the frozen scorer. Both histories
must give the same cropped lists. Append every accepted ID to both readers
only after the checks, including on closed gates.

## Separate optional 4K check

Use identical controls on backoff_shared/result.json, SHA-256
9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3.
Verify the complete prior aggregate with its original historical recovery.
Check 16 common prefixes of 3,840 IDs with 256 more accepted tokens each
and no crop or exchange. The five scored readers share one posting stream
per text. Require byte identity separately. Neither check substitutes for
the other.

## Receipts and exclusions

Reject any discrepancy. Publish only code, input and binary commitments,
aggregate builds, prefills, appends, queries, ordered votes, equality checks
and static storage. Reconcile counts against the corresponding pinned
aggregate. Rebuild from source for a second replay and compare the two
receipts. No IDs, positions of individual votes, paths, timings, records or
per-case digests leave the audit.

Measure resident array payload by summing NumPy prefix, key and position
array byte lengths, and checking the compiled reader's fixed layout.
Separate control fields and the reusable output buffer. The comparison
omits Python objects including dynamic suffix dictionaries, allocator
overhead, caller input, sorting scratch, independent scans, verification
copies and shared libraries. It gives no peak memory, speed, deployment,
model quality or worst-case search guarantee.
