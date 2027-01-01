# Changing the architecture or adding a query

Positive effects favor H/L in column A and a second read in column Q. The difference favors H1 over F2 when positive. The pointwise 95% interval and language columns apply only to this difference. Latest accuracy uses percentage points. The other rows use nats saved per target.

| Step | Width | Outcome | A | Q | A − Q [95%] | English | Chinese |
|---:|---:|---|---:|---:|---:|---:|---:|
| [10,882](../within_width/evidence/step-10882.json) | [65,536](../window_gain/evidence/windows-10882.json) | Latest (pp) | +25.00 | +0.00 | +25.00 [+7.50, +42.50] | +10.00 | +40.00 |
| [10,882](../within_width/evidence/step-10882.json) | [65,536](../window_gain/evidence/windows-10882.json) | Full NLL saved | -0.26491 | -0.02880 | -0.23611 [-0.28030, -0.19083] | -0.23961 | -0.23261 |
| [10,882](../within_width/evidence/step-10882.json) | [65,536](../window_gain/evidence/windows-10882.json) | 4K NLL saved | -0.24822 | -0.03047 | -0.21775 [-0.25872, -0.17558] | -0.21196 | -0.22354 |
| [10,882](../within_width/evidence/step-10882.json) | [65,536](../window_gain/evidence/windows-10882.json) | Extra window gain | -0.01669 | +0.00166 | -0.01836 [-0.02882, -0.00836] | -0.02765 | -0.00907 |
| [11,394](../within_width/evidence/step-11394.json) | [131,072](../window_gain/evidence/windows-11394.json) | Latest (pp) | +26.25 | +8.75 | +17.50 [+2.50, +35.00] | +25.00 | +10.00 |
| [11,394](../within_width/evidence/step-11394.json) | [131,072](../window_gain/evidence/windows-11394.json) | Full NLL saved | -0.26019 | -0.02810 | -0.23210 [-0.27926, -0.18181] | -0.21267 | -0.25153 |
| [11,394](../within_width/evidence/step-11394.json) | [131,072](../window_gain/evidence/windows-11394.json) | 4K NLL saved | -0.24265 | -0.02932 | -0.21333 [-0.25811, -0.16595] | -0.18604 | -0.24062 |
| [11,394](../within_width/evidence/step-11394.json) | [131,072](../window_gain/evidence/windows-11394.json) | Extra window gain | -0.01755 | +0.00122 | -0.01877 [-0.02991, -0.00763] | -0.02663 | -0.01091 |
| [11,650](../within_width/evidence/step-11650.json) | [262,144](../window_gain/evidence/windows-11650.json) | Latest (pp) | +15.00 | +10.00 | +5.00 [-12.50, +22.50] | +15.00 | -5.00 |
| [11,650](../within_width/evidence/step-11650.json) | [262,144](../window_gain/evidence/windows-11650.json) | Full NLL saved | -0.25530 | -0.02470 | -0.23060 [-0.27748, -0.18155] | -0.21746 | -0.24373 |
| [11,650](../within_width/evidence/step-11650.json) | [262,144](../window_gain/evidence/windows-11650.json) | 4K NLL saved | -0.23947 | -0.02558 | -0.21388 [-0.25755, -0.16856] | -0.19297 | -0.23479 |
| [11,650](../within_width/evidence/step-11650.json) | [262,144](../window_gain/evidence/windows-11650.json) | Extra window gain | -0.01583 | +0.00088 | -0.01672 [-0.02641, -0.00682] | -0.02449 | -0.00894 |
| [11,778](../within_width/evidence/step-11778.json) | [524,288](../window_gain/evidence/windows-11778.json) | Latest (pp) | +17.50 | +7.50 | +10.00 [-5.00, +25.00] | +20.00 | +0.00 |
| [11,778](../within_width/evidence/step-11778.json) | [524,288](../window_gain/evidence/windows-11778.json) | Full NLL saved | -0.26791 | -0.02404 | -0.24387 [-0.29108, -0.19530] | -0.23692 | -0.25082 |
| [11,778](../within_width/evidence/step-11778.json) | [524,288](../window_gain/evidence/windows-11778.json) | 4K NLL saved | -0.25078 | -0.02557 | -0.22521 [-0.26816, -0.18093] | -0.21135 | -0.23907 |
| [11,778](../within_width/evidence/step-11778.json) | [524,288](../window_gain/evidence/windows-11778.json) | Extra window gain | -0.01713 | +0.00153 | -0.01866 [-0.02940, -0.00804] | -0.02557 | -0.01175 |

At step 11,650 the [fixed 131K probe](../fixed_131/FINAL.md) gave H1 33/40 and F2 22/40 latest answers, a difference of +27.5 points. Keeping each reader’s weights fixed, the native 262K difference was +5.0 points. The injections differ across widths. The fixed probe supplies counts only for this contrast.

See the [factor definitions and limitations](README.md). The two input widths in each packed comparison score the same targets. A negative extra window effect means a weaker benefit or a larger penalty from more context.

Additional 11,778 commitments for [windows](../window_gain/evidence/windows-11778.json) `c857979a45f67b4481f128c1c52814d31277ed89f51447bf7937975bd0d67776` and [paired effects](../within_width/evidence/step-11778.json) `23ca5bcf215b0d72264bf07d9a9b80f01e761390e5083dbdf0033bc1a002439d`.
