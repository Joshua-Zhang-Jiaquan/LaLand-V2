# Can page similarity transfer across slots and IDs?

[Registered design](DESIGN.md) · [Method](README.md) · [Full aggregate](result.json)

**New layouts (primary) fail. Reused layouts fail. Joint screen fail.**

Each challenge requires lower centered loss than both null and additive and more than 96 strict wins over the other answer. Greedy chooses among all 96 tokens. P is the geometric mean probability of the observed token. Complete requires all 16 greedy answers in one layout. Tables and Roles are separate loss checks against both aligned and cross, and against pooled roles, respectively.

| Set | Challenge | NLL | P | Greedy /192 | Strict /192 | Complete /12 | Recovery | Tables | Roles |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| New | split | 0.752192 | 0.471332 | 122 | 122 | 0 | fail | fail | fail |
| New | unseen | 0.752192 | 0.471332 | 122 | 122 | 0 | fail | fail | fail |
| New | distractors | 1.016855 | 0.361731 | 100 | 100 | 0 | fail | fail | fail |
| Reused | split | 0.749610 | 0.472551 | 124 | 124 | 0 | fail | fail | fail |
| Reused | unseen | 0.749610 | 0.472551 | 124 | 124 | 0 | fail | fail | fail |
| Reused | distractors | 1.040174 | 0.353393 | 96 | 96 | 0 | fail | fail | fail |

## Paired gain over controls

Each cell shows comparator minus centered NLL, followed by whole layouts with positive / negative / tied gains at tolerance 1e-12. Positive favors centered. The full aggregate includes directions against all eight alternatives.

| Set | Challenge | Null | Additive | Raw | Pooled | Aligned | Cross |
|---|---|---:|---:|---:|---:|---:|---:|
| New | split | -0.0565 (6/6/0) | -0.0573 (6/6/0) | -0.0081 (6/6/0) | -0.0521 (6/6/0) | +0.1037 (8/4/0) | -0.3498 (0/12/0) |
| New | unseen | -0.0565 (6/6/0) | -0.0563 (6/6/0) | -0.0081 (6/6/0) | -0.0521 (6/6/0) | +0.1038 (8/4/0) | -0.0262 (7/5/0) |
| New | distractors | -0.3211 (0/12/0) | -0.3228 (0/12/0) | +1.8924 (12/0/0) | -0.3236 (0/12/0) | -0.8132 (0/12/0) | +0.0810 (8/4/0) |
| Reused | split | -0.0539 (6/6/0) | -0.0547 (6/6/0) | -0.0956 (4/8/0) | -0.0489 (6/6/0) | +0.1064 (9/3/0) | -0.3433 (0/12/0) |
| Reused | unseen | -0.0539 (6/6/0) | -0.0537 (6/6/0) | -0.0956 (4/8/0) | -0.0489 (6/6/0) | +0.1065 (9/3/0) | -0.0219 (6/6/0) |
| Reused | distractors | -0.3445 (0/12/0) | -0.3461 (0/12/0) | +1.7357 (12/0/0) | -0.3466 (0/12/0) | -0.8430 (0/12/0) | +0.0900 (8/4/0) |

## All heads, nats per answer

Centered subtracts within-page collisions from between-page collisions. Pooled averages this feature over random balanced page assignments, retaining total collision information. Null uses only the intercept. The final four columns reproduce the [earlier ID-specific heads](../pair_probability/TABLES.md). All four-record panels have 192 rows. The two-record panels each have 96 rows over 24 shared families.

| Set | Panel | Both pages | Centered | Raw | Within | Pooled | Null | Add | Aligned | Shifted | Cross |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| New | fresh | 192/192 | 0.75219 | 0.74407 | 0.69546 | 0.70012 | 0.69572 | 0.69494 | 0.02999 | 0.69575 | 0.40234 |
| New | common | 192/192 | 0.75219 | 0.74407 | 0.69546 | 0.70012 | 0.69572 | 0.69494 | 0.02999 | 0.69574 | 0.40234 |
| New | split | 192/192 | 0.75219 | 0.74407 | 0.69546 | 0.70012 | 0.69572 | 0.69494 | 0.85591 | 0.69574 | 0.40234 |
| New | unseen | 192/192 | 0.75219 | 0.74407 | 0.69546 | 0.70012 | 0.69572 | 0.69593 | 0.85602 | 0.69577 | 0.72604 |
| New | distractors | 192/192 | 1.01685 | 2.90921 | 0.69404 | 0.69324 | 0.69572 | 0.69409 | 0.20369 | 0.69573 | 1.09788 |
| Reused | 640 | 96/96 | 0.67435 | 0.66067 | 0.69581 | 0.70088 | 0.69572 | 0.69494 | 0.02999 | 0.69574 | 0.40069 |
| Reused | 1280 | 96/96 | 0.67435 | 0.66067 | 0.69581 | 0.70088 | 0.69572 | 0.69494 | 0.02999 | 0.69574 | 0.40069 |
| Reused | binding | 192/192 | 0.67734 | 0.61347 | 0.69548 | 0.70050 | 0.69572 | 0.69497 | 0.03002 | 0.69568 | 0.39042 |
| Reused | fresh | 192/192 | 0.74961 | 0.65405 | 0.69560 | 0.70075 | 0.69572 | 0.69489 | 0.03002 | 0.69568 | 0.40626 |
| Reused | common | 192/192 | 0.74961 | 0.65405 | 0.69560 | 0.70075 | 0.69572 | 0.69489 | 0.03002 | 0.69571 | 0.40626 |
| Reused | split | 192/192 | 0.74961 | 0.65405 | 0.69560 | 0.70075 | 0.69572 | 0.69489 | 0.85602 | 0.69571 | 0.40626 |
| Reused | unseen | 192/192 | 0.74961 | 0.65405 | 0.69560 | 0.70075 | 0.69572 | 0.69587 | 0.85615 | 0.69572 | 0.72772 |
| Reused | distractors | 192/192 | 1.04017 | 2.77590 | 0.69414 | 0.69358 | 0.69572 | 0.69408 | 0.19716 | 0.69565 | 1.13016 |

## Adding distractors

At fixed retrieval, identical additions to both pages cancel in the signed histogram difference. The displaced filler tokens can still change this vector. A smaller squared norm increases the centered feature. The last four columns count only matched additions.

| Set | Retrieval changed | Additions unequal | Matched /192 | Vector changed | Norm lower | Same | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|
| New | 0 | 0 | 192 | 192 | 160 | 28 | 4 |
| Reused | 0 | 0 | 192 | 192 | 172 | 20 | 0 |

## Fitting work and limits

Nine heads each took 192 updates on the same 768 generated examples. FP64 counts include intercepts. Each scalar head visits individual IDs and groups them by distinct histogram bin, even for null. Earlier heads count unigram or pair visits and distinct feature keys. These units omit retrieval, auditing and optimization costs and do not measure speed.

| Head | FP64 scalars | Visits per forward | Bins or keys per forward |
|---|---:|---:|---:|
| Centered | 192 | 32 | 29.83 |
| Raw | 192 | 32 | 29.83 |
| Within | 192 | 32 | 29.83 |
| Pooled | 192 | 32 | 29.83 |
| Null | 192 | 32 | 29.83 |
| Add | 7,968 | 32 | 29.83 |
| Aligned | 123,264 | 16 | 15.99 |
| Shifted | 146,976 | 16 | 15.99 |
| Cross | 323,520 | 256 | 242.18 |

The capture checked page swaps, independent slot changes and ID renaming on 3,072 inputs including fitting. Scalar predictions coincide across fresh, common, split and unseen by construction. These views count as one invariance check. The new 12 layouts share the generator with development data. A single seed and aggregate counts cannot estimate training variation or paired loss intervals.

The replay checks aggregate identities, paired arithmetic, decisions and the published baseline. It relies on the pinned capture for rowwise checks. The new inputs use the lexical oracle only. The readout bypasses neural memory and cannot establish natural-language transfer.

Aggregate SHA-256 `8f9b4aa4825fa504660d7dae602214da0f1f50b09d654ae43011169ca4e8f251`
