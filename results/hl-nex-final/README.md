# H/L Nex-N3 pilot — final step 3,815

The pilot completed the full 3,815-update horizon (seed 42, 8×H100).

## Final development loss (BF16, 32 windows, 10,000 bootstrap draws)

| Domain | Full H/L CE |
|---|---:|
| English | 3.893 |
| Chinese | 4.325 |
| Math | 2.747 |
| QA | 1.933 |
| **Macro** | **3.224** |

## Conclusion

- **Zero-gate** at 3,815: disabling H feedback changes macro CE by ~0 (delta ≈ 0), so the trained H branch provides no measurable inference benefit.
- **Matched-budget** (`audit3815.json`): L-only reaches CE 3.224 at step 3,815 in 75.2 H100-hours; H/L reaches only 3.404 at step 3,000 in 74.0 hours (≈22% slower per step). `low_minus_hl = −0.180`, i.e. the L-only baseline is better at equal compute.
- H's single global gate collapsed to ~0 during training, so the H feedback branch does not earn its added cost on this 543M-parameter, Nex-N3 scale.

Full paired/gate/audit JSONs are in this directory.
