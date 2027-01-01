# Decisions at completed development boundaries

These are development results at seed 42. Each language requires at least 14 of 20 correct regions and two more exact answers with the target present than after removal. Every domain’s 4K loss must be within 2% of its best earlier reference. The 65K and 262K boundaries also require a 131K check after a primary pass.

| Reader | Step | Decision | Width | Check | English region / net | Chinese region / net | Smallest 4K margin | Failures |
|---|---:|---|---:|---|---:|---:|---:|---|
| [F1](evidence/F1-10882.json) | 10,882 | Pass | 65,536 | Primary | 20 / +20 | 20 / +20 | +0.20390 | None |
| [F1](evidence/F1-10882.json) | 10,882 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.20390 | None |
| [F2](evidence/F2-10882.json) | 10,882 | Pass | 65,536 | Primary | 20 / +20 | 20 / +20 | +0.20421 | None |
| [F2](evidence/F2-10882.json) | 10,882 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.20421 | None |
| [H1](evidence/H1-10882.json) | 10,882 | Pass | 65,536 | Primary | 20 / +20 | 20 / +20 | +0.24453 | None |
| [H1](evidence/H1-10882.json) | 10,882 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.24453 | None |
| [H2](evidence/H2-10882.json) | 10,882 | Pass | 65,536 | Primary | 20 / +20 | 20 / +20 | +0.23012 | None |
| [H2](evidence/H2-10882.json) | 10,882 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.23012 | None |
| [F1](evidence/F1-11394.json) | 11,394 | Pass | 131,072 | Primary | 20 / +20 | 20 / +20 | +0.10262 | None |
| [F2](evidence/F2-11394.json) | 11,394 | Pass | 131,072 | Primary | 20 / +20 | 20 / +20 | +0.09712 | None |
| [H1](evidence/H1-11394.json) | 11,394 | Pass | 131,072 | Primary | 20 / +20 | 20 / +20 | +0.10723 | None |
| [H2](evidence/H2-11394.json) | 11,394 | Pass | 131,072 | Primary | 20 / +20 | 20 / +20 | +0.10834 | None |
| [F1](evidence/F1-11650.json) | 11,650 | Pass | 262,144 | Primary | 20 / +20 | 20 / +20 | +0.07974 | None |
| [F1](evidence/F1-11650.json) | 11,650 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.07974 | None |
| [F2](evidence/F2-11650.json) | 11,650 | Pass | 262,144 | Primary | 20 / +20 | 20 / +20 | +0.08186 | None |
| [F2](evidence/F2-11650.json) | 11,650 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.08186 | None |
| [H1](evidence/H1-11650.json) | 11,650 | Pass | 262,144 | Primary | 20 / +20 | 20 / +20 | +0.08394 | None |
| [H1](evidence/H1-11650.json) | 11,650 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.08394 | None |
| [H2](evidence/H2-11650.json) | 11,650 | Pass | 262,144 | Primary | 20 / +20 | 20 / +20 | +0.09636 | None |
| [H2](evidence/H2-11650.json) | 11,650 | Pass | 131,072 | Additional | 20 / +20 | 20 / +20 | +0.09636 | None |
| [F1](evidence/F1-11778.json) | 11,778 | Pass | 524,288 | Primary | 20 / +20 | 20 / +20 | +0.05504 | None |
| [F2](evidence/F2-11778.json) | 11,778 | Pass | 524,288 | Primary | 20 / +20 | 20 / +20 | +0.05641 | None |
| [H1](evidence/H1-11778.json) | 11,778 | Pass | 524,288 | Primary | 20 / +20 | 20 / +20 | +0.04735 | None |
| [H2](evidence/H2-11778.json) | 11,778 | Pass | 524,288 | Primary | 20 / +20 | 20 / +20 | +0.05590 | None |

A positive margin means the 4K loss stayed below its ceiling. Decision refers to the full boundary. Additional probes share the preceding references. A pass allows hardware qualification for a longer stage when the run is eligible. It cannot demonstrate a natural long-document advantage or establish that the next job started.
