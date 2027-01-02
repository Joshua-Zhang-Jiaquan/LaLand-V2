# What does a remote successor contribute at the current prediction?

The fixed 4K F2 decoder and learned pointer scored 256 targets on each of 40 packed development histories at step 11,778. Before voting, the intervention rotates values from the first 258,048 positions by half that opening. Both ends of every substitution are at least 265,985 positions from the first target. Lookup and intact prior weights stay fixed. Only the unaltered observation updates those weights.

Path | Nats per target | English | Chinese
---|---:|---:|---:
| intact | 4.067260072 | 3.505922560 | 4.628597583 |
| exact | 4.244166235 | 3.855469792 | 4.632862679 |
| short | 4.075044559 | 3.515576334 | 4.634512785 |
| both | 4.251950723 | 3.865123565 | 4.638777881 |
| recent | 4.169529073 | 3.709500501 | 4.629557646 |

## Unconditional paired effects

Positive gain means lower loss for intact. Exact and short rotate the values on one gate each. Both rotates either gate on the current step. Recent is the parent's independently updated 266,240-position control. The joint test against both rotation and recent retrieval **did not pass**.

Control | Gain | English | Chinese | Joint 95% band | Direction | Supported / unsupported
---|---:|---:|---:|---:|---|---:
| exact | +0.176906 | +0.349547 | +0.0042651 | [-0.167706, +0.521518] | unresolved | +0.177066 / -0.000159751 |
| short | +0.00778449 | +0.00965377 | +0.0059152 | [+0.0038829, +0.0116861] | gain | +0.00789082 / -0.000106335 |
| both | +0.184691 | +0.359201 | +0.0101803 | [-0.159092, +0.528473] | unresolved | +0.184957 / -0.000266087 |
| recent | +0.102269 | +0.203578 | +0.000960062 | [-0.107664, +0.312202] | unresolved | +0.110246 / -0.00797731 |

Control | Pairs + / − / tie | Median | Removed | Remaining mean | Pointwise 95%
---|---:|---:|---:|---:|---:
| exact | 17 / 1 / 2 | +0.00151129 | 3 | +0.00340023 | [+0.00342455, +0.516719] |
| short | 18 / 2 / 0 | +0.00560138 | 3 | +0.0051786 | [+0.00454267, +0.011668] |
| both | 19 / 1 / 0 | +0.00922375 | 3 | +0.00973814 | [+0.00958252, +0.524615] |
| recent | 8 / 12 / 0 | -0.000622376 | 3 | -0.00368887 | [-0.0046075, +0.310066] |

All 10,240 targets count, including unchanged forecasts. The simultaneous bands use the largest absolute centered bootstrap error scaled by each fixed bootstrap SD across four effects. The common critical value was 2.145123. The 10,000 draws resample whole reciprocal pairs within language using PCG64 seed 42. Constant effects remain unresolved. Removing up to three largest positive pairs, medians and pointwise intervals are descriptive.

## Activity and support

Gate | Active | Votes / selected | Remote / changed | Selected remote / changed | Eligible sites | Changed distributions | Changed losses | Conditional eligible / changed
---|---:|---:|---:|---:|---:|---:|---:|---:
| exact | 1850 | 3995 / 3343 | 747 / 744 | 658 / 655 | 531 | 530 | 322 | +3.41152 / +3.41796 |
| short | 8208 | 51298 / 51298 | 3921 / 3882 | 3921 / 3882 | 2155 | 2144 | 402 | +0.0369899 / +0.0371796 |
| both | 10058 | 55293 / 54641 | 4668 / 4626 | 4579 / 4537 | 2686 | 2674 | 724 | +0.704107 / +0.707267 |

Neither gate was active at 182 targets. Exact selects all longest ties. Short keeps all occupied lists with multiplicity. Eligible sites have at least one selected remote vote. Conditional gains on eligible sites or changed distributions are descriptive. A dash denotes an empty set.

Control | Shared | Intact only | Control only | Neither
---|---:|---:|---:|---:
| exact | 3429 (+0.00114933) | 288 (+0.175917) | 1 (-0.000159751) | 6522 (0) |
| short | 3592 (+0.00183701) | 125 (+0.00605382) | 10 (-0.000106335) | 6513 (0) |
| both | 3304 (+0.00298634) | 413 (+0.18197) | 11 (-0.000266087) | 6512 (0) |
| recent | 3374 (+0.00390832) | 343 (+0.106338) | 30 (-0.00285615) | 6493 (-0.00512117) |

Each cell reports target count and signed contribution to the all-target gain. Support means the accepted ID received a selected sparse vote. Only the recent control can change loss on a target unsupported in both forecasts.

Short-list sensitivity | Targets | All-target contribution
---|---:|---:
| Distinct count changed | 516 | +0.00223426 |
| Interpolation weight changed | 396 | +0.00172405 |

Only noninitial occupied short lists use a distinct-count-dependent interpolation weight. These two sensitivity groups overlap. The short intervention can change these weights as well as the voted words.

The maximum absolute gate interaction was 0. The maximum numerical audit discrepancy was 1.77636e-15. The two gates are mutually exclusive, so exact plus short equals both at every step.

This exploratory comparison reuses packed sources and one training seed. Disrupting values can add misleading votes. It cannot establish learned neural recall, semantic archive quality, independent transfer, long-document reasoning or serving speed.

[Protocol](DESIGN.md) · [Calibrated parent](../archive_calibration/TABLES.md)

Aggregate SHA-256 `d7900eaf359cb9852b17acb4992ae0035baeda93d4a74827def2a72a30137704`
