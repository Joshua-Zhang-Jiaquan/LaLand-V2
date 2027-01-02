# Immediate value of distant occurrences at fixed vote shares

The predeclared short-gate utility check **did not pass**. It requires the intact score to beat both returning the distant shares to F2 and rotating the words at those shares, with positive lower bounds in the six-comparison family.

At each position the 4K decoder, original lookup, calibration weights and local occurrences stay fixed. The opening comprises 258,048 positions of the packed 524,288-position history. Every changed successor is at least 265,985 positions earlier than the first scored token. Only intact observations advance the state.

## All 10,240 targets

Path | Nats per target | English | Chinese
---|---:|---:|---:
| intact | 4.067260072 | 3.505922560 | 4.628597583 |
| short_abstain | 4.068389058 | 3.508880607 | 4.627897508 |
| short_rotate | 4.075415001 | 3.515658663 | 4.635171338 |
| exact_abstain | 4.172733615 | 3.716187094 | 4.629280136 |
| exact_rotate | 4.244166235 | 3.855469792 | 4.632862679 |
| both_abstain | 4.173862601 | 3.719145141 | 4.628580061 |
| both_rotate | 4.252321164 | 3.865205895 | 4.639436434 |

Positive gain favors the intact forecast over the indicated control. Short is primary. Exact and Both are secondary. All positions count, including inactive gates and unchanged forecasts.

Control | Gain | English | Chinese | Joint 95% band | Direction
---|---:|---:|---:|---:|---
| short_abstain | +0.00112899 | +0.00295805 | -0.000700075 | [-0.00258754, +0.00484551] | unresolved |
| short_rotate | +0.00815493 | +0.0097361 | +0.00657375 | [+0.00390182, +0.012408] | gain |
| exact_abstain | +0.105474 | +0.210265 | +0.000682553 | [-0.12136, +0.332307] | unresolved |
| exact_rotate | +0.176906 | +0.349547 | +0.0042651 | [-0.186791, +0.540604] | unresolved |
| both_abstain | +0.106603 | +0.213223 | -1.75224e-05 | [-0.119404, +0.332609] | unresolved |
| both_rotate | +0.185061 | +0.359283 | +0.0108389 | [-0.177673, +0.547795] | unresolved |

Control | Positive / negative / tied pairs | Median | Removed | Remaining mean | Pointwise 95%
---|---:|---:|---:|---:|---:
| short_abstain | 8 / 12 / 0 | -0.00131159 | 3 | -0.001384 | [-0.00170665, +0.0046385] |
| short_rotate | 20 / 0 / 0 | +0.00578005 | 3 | +0.00546406 | [+0.00481656, +0.0121337] |
| exact_abstain | 6 / 14 / 0 | -0.000657455 | 3 | -0.0019167 | [-0.00206478, +0.317136] |
| exact_rotate | 17 / 1 / 2 | +0.00151129 | 3 | +0.00340023 | [+0.00342455, +0.516719] |
| both_abstain | 8 / 12 / 0 | -0.000979588 | 3 | -0.00192597 | [-0.00223408, +0.318391] |
| both_rotate | 20 / 0 / 0 | +0.0093424 | 3 | +0.0101768 | [+0.00994854, +0.524894] |

All six comparisons use the same 10,000 draws over whole reciprocal pairs, ten per language. Simultaneous bands use a fixed bootstrap SD per effect and the common critical value 2.263926. Constants remain unresolved. Removing up to three positive pairs and using pointwise intervals are descriptive checks.

## Where probability mass goes

Gate | Active | Eligible | Remote votes | Mass per target | Per eligible | On accepted word
---|---:|---:|---:|---:|---:|---:
| short | 8208 | 2155 | 3921 | 0.00637776758 | 0.0303054942 | 0.000978776449 |
| exact | 1850 | 531 | 658 | 0.0276866496 | 0.53391957 | 0.0232242317 |
| both | 10058 | 2686 | 4579 | 0.0340644172 | 0.129865835 | 0.0242030082 |

Mean mass per target | Overall | English | Chinese
---|---:|---:|---:
| one | 0.00179154651 | 0.000854499495 | 0.00272859352 |
| two | 0.00294877489 | 0.00301781367 | 0.00287973611 |
| three | 0.00163744618 | 0.00251061148 | 0.000764280884 |
| exact | 0.0276866496 | 0.0524728886 | 0.00290041056 |

An eligible prediction has at least one selected remote vote. Mass includes the calibrated copy fraction. Lengths one, two and three are short lists. Exact counts the longest four-ID query matches with extensions through sixteen IDs. Duplicate occurrences retain separate shares.

## Tradeoff when returning mass to the native reader

Gate | Accepted ID support | Sites | Intact better / worse | Benefit | Cost | Net
---|---|---:|---:|---:|---:|---:
| short | overlap | 210 | 190 / 20 | +0.00175218 | -1.48554e-05 | +0.00173732 |
| short | remote_only | 128 | 113 / 15 | +0.00547133 | -1.09202e-05 | +0.00546041 |
| short | local_only | 380 | 0 / 380 | 0 | -0.000866978 | -0.000866978 |
| short | neither | 1437 | 0 / 1437 | 0 | -0.00520177 | -0.00520177 |
| exact | overlap | 32 | 31 / 1 | +0.000630379 | -4.09455e-06 | +0.000626284 |
| exact | remote_only | 289 | 287 / 2 | +0.111034 | -1.19474e-06 | +0.111033 |
| exact | local_only | 21 | 0 / 21 | 0 | -0.000119814 | -0.000119814 |
| exact | neither | 189 | 0 / 189 | 0 | -0.00606551 | -0.00606551 |
| both | overlap | 242 | 221 / 21 | +0.00238256 | -1.895e-05 | +0.00236361 |
| both | remote_only | 417 | 400 / 17 | +0.116505 | -1.21149e-05 | +0.116493 |
| both | local_only | 401 | 0 / 401 | 0 | -0.000986792 | -0.000986792 |
| both | neither | 1626 | 0 / 1626 | 0 | -0.0112673 | -0.0112673 |

These groups partition eligible predictions by support from the original remote and local votes. Overlap means both support the accepted word. Benefit and cost sum the positive and negative parts of abstention loss minus intact loss, each divided by all 10,240 targets. On a remote miss abstention can only help or tie.

## Sparse support before and after each intervention

Control | Shared | Intact only | Control only | Neither
---|---:|---:|---:|---:
| short_abstain | 3589 (+0.000870343) | 128 (+0.00546041) | 0 (0) | 6523 (-0.00520177) |
| short_rotate | 3592 (+0.0022109) | 125 (+0.00605382) | 10 (-0.000109785) | 6513 (0) |
| exact_abstain | 3428 (+0.00050647) | 289 (+0.111033) | 0 (0) | 6523 (-0.00606551) |
| exact_rotate | 3429 (+0.00114933) | 288 (+0.175917) | 1 (-0.000159751) | 6522 (0) |
| both_abstain | 3300 (+0.00137681) | 417 (+0.116493) | 0 (0) | 6523 (-0.0112673) |
| both_rotate | 3304 (+0.00336023) | 413 (+0.18197) | 11 (-0.000269536) | 6512 (0) |

Each cell gives the number of targets and their contribution to the unconditional mean. Neural probability alone does not confer sparse support.

The earlier rotation changed short interpolation weights at 396 targets. Their contributions were +0.00172405 nats under the previous rotation, +0.00209449 at fixed shares and +0.000821103 under abstention. This partition is descriptive.

## Replay checks

Maximum absolute discrepancy | Value
---|---:
| conservation | 2.22045e-16 |
| ledger | 1.11022e-16 |
| likelihood | 8.88178e-16 |
| probability_identity | 2.22045e-16 |
| unchanged_weights | 0 |
| abstain gate interaction | 0 |
| rotate gate interaction | 0 |

The original diagnostic informed this follow-up. These are immediate controlled effects in one seed on repeatedly examined packed development histories. The prior recent comparison remains separate. No conclusion about deployment, learned neural memory, compact semantic keys, long-document reasoning, generalization or speed follows.

[Protocol](DESIGN.md) · [Original value intervention](../remote_value/DESIGN.md)

Aggregate SHA-256 `74c1f6ad71401c699e52aa0b1a8eb93d0a57fc448d3737dd84c286f59ba1d840`
