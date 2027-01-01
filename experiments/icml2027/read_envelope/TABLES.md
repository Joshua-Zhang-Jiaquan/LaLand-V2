# How many background pages can receive a concentrated linear read?

These are mathematical upper bounds for the last 32-token block of each scheduled width. They describe one fixed prefix with positive additive writes in exact arithmetic. They give no estimate of actual answers, loss or retrieval accuracy. [Proof and assumptions](README.md)

Each row assumes the latest page and two valid lexical pages are already in exact attention. Percentages divide the upper bound on qualifying pages by the number remaining. The bounds need not be tight. Each page may have a different best query, slot, round and KV head.

| Total positions | Background pages | At least 1% | At least 5% | At least 10% | At least 25% |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 1,019 | 1,019 (100.00%) | 1,019 (100.00%) | 1,019 (100.00%) | 768 (75.37%) |
| 65,536 | 4,091 | 4,091 (100.00%) | 4,091 (100.00%) | 2,304 (56.32%) | 768 (18.77%) |
| 131,072 | 8,187 | 8,187 (100.00%) | 4,864 (59.41%) | 2,304 (28.14%) | 768 (9.38%) |
| 262,144 | 16,379 | 16,379 (100.00%) | 4,864 (29.70%) | 2,304 (14.07%) | 768 (4.69%) |
| 524,288 | 32,763 | 25,344 (77.36%) | 4,864 (14.85%) | 2,304 (7.03%) | 768 (2.34%) |

If the two lexical exclusions could change with every read, the corresponding 10% bound at 524,288 would be 2,816 of 32,765 older pages. This counts a page only while it remains in the linear bank. An exact fetch can retrieve a page outside this bound.

## Small exact example

One page has exponentials (100, 1, 1). Eight others use (1, 1, 1). The arbitrary-feature upper bound on the first page is 25/93 (26.88%). The exact supremum for a paired softmax with unconstrained logits is 2525/11637 (21.70%). Only the looser relaxation allows a quarter of the mass. Repeating every token 16 times within its page leaves both ratios unchanged.

The calculation assumes one unchanged write matrix per KV head. A different prefix, a changed writer, an exact page lookup and a signed correction in hidden space each require separate analysis.
