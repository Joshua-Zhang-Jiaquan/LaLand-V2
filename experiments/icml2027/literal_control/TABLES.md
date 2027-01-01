# Distance and a literal control on the 524K development panel

The **original** record ends 275,660 to 511,180 positions before the query. The added record with a new value for the same key ends **108** positions before it. The record for the unrelated key ends **236** positions before it. These are intervening token counts. An answer using the later record alone is a local answer.

All conditions use the same 40 backgrounds. The rule scans for the last complete match to the final eight IDs and copies the next four. It knows both lengths. The 4K condition limits only this rule to 4,064 visible tokens. The original 32-token prediction block is excluded in each view.

| Method | Step | Original | Removed | Net | Latest | Stale | Other key |
|---|---:|---:|---:|---:|---:|---:|---:|
| Last match at 4K | — | 0 | 0 | 0 | 40 | 0 | 40 |
| Last match at 524K | — | 40 | 0 | 40 | 40 | 0 | 40 |
| F1 | [11,770](../window_gain/evidence/windows-11770.json) | 39 | 0 | 39 | 27 | 12 | 40 |
| F2 | [11,770](../window_gain/evidence/windows-11770.json) | 40 | 0 | 40 | 29 | 11 | 40 |
| H1 | [11,770](../window_gain/evidence/windows-11770.json) | 40 | 0 | 40 | 33 | 7 | 39 |
| H2 | [11,770](../window_gain/evidence/windows-11770.json) | 40 | 0 | 40 | 38 | 2 | 40 |
| F1 | [11,778](../window_gain/evidence/windows-11778.json) | 40 | 0 | 40 | 27 | 12 | 40 |
| F2 | [11,778](../window_gain/evidence/windows-11778.json) | 40 | 0 | 40 | 28 | 12 | 40 |
| H1 | [11,778](../window_gain/evidence/windows-11778.json) | 40 | 0 | 40 | 32 | 8 | 39 |
| H2 | [11,778](../window_gain/evidence/windows-11778.json) | 40 | 0 | 40 | 37 | 3 | 39 |

Removed counts reproductions of the old value when it is absent. Net subtracts removed from original. Stale counts reproductions of the original after a second record has been added. Latest and stale do not exhaust possible outcomes.

| View | Abstained on original | Removed | Revised | Other key |
|---|---:|---:|---:|---:|
| 4,096 | 40 | 40 | 0 | 0 |
| 524,288 | 0 | 40 | 0 | 0 |

[Protocol](DESIGN.md) · [Counts by language](audit.json). The rule is a format-specific check on training-side development probes. No confidence statement, architecture choice, general retrieval or speed claim follows. The primary and confirmation distance definitions differ.
