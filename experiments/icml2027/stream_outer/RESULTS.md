# Cycle-four CPU restart and matrix checks

The [aggregate](work.json) reproduced byte for byte in two executions of the [registered harness](AUDIT.md). F1, F2, H1 and H2 each passed both activation modes. The two-update runs give 16 trajectories, 24 bypass comparisons and 32 in-memory restores. All 144 comparisons against archived ordinary-step fields also agreed.

The generated cases have four 64-position segments grouped in pairs. In every active comparison the original and the private nested control entered segment bodies four times during forward and six times after forward. Bypassing the outer checkpoint cut the latter count from six to four, retaining each inner checkpoint. The model types, forward reduction tree and grouping at each update stayed fixed. The harness required exact equality for outputs, normalized loss, gradients, optimizer moments, restored parameter groups and final model state.

| Original mode | Scored targets | Matched updates | Reduction in counted matrix arithmetic across arms |
|---|---:|---:|---:|
| Reuse BF16 table cast | 256 | 8 | 9.571–9.648% |
| Reuse BF16 table cast | 11 | 4 | 9.581–9.661% |
| Reuse cast and retain segment activations | 256 | 8 | 11.053–11.059% |
| Reuse cast and retain segment activations | 11 | 4 | 11.049–11.055% |

Divide each step's saved count by its control's forward plus backward count. Each count uses two operations per multiply-add for the observed `mm` and `bmm` operators. Do not add these percentages to savings from other baselines. At the live 65K stage the outer group already covers all segments, so this intervention does not apply there. Only wider stages use multiple outer groups in this schedule.

The examples use a tiny CPU configuration. They do not measure peak memory, elapsed-time savings, communication, total training FLOPs or H100 numerical agreement. A newly versioned isolated accelerator probe and comparison against the original execution would be needed before use. The active trajectory and its source snapshot are unchanged.
