# LaLand-V2 ICML 2027 operations

Work from the pinned research baseline in [PLAN.md](PLAN.md). Keep all pilot sources, training directories and historical releases immutable. Use one worktree per specialist. The lead coordinates architecture, training infrastructure and evaluation concurrently, rotating reviewer and paper roles as dependencies clear.

| Owner | Scope | Required independent check |
|---|---|---|
| Architecture | Memory, routing, recurrent cell, decoder | Numerical reviewer checks reference parity and prefix isolation |
| Training | Optimization, objective, accumulation and recovery | Compare replay, gradients and global denominators |
| Evaluation | Development and locked adapters, inference, inference costs | Lead verifies paired identities, metrics and sealing |
| Operations | One publisher and one scheduler writer under the lead | Verify remote trees and scheduler receipts |
| Paper | LaTeX, citations, figures and claim register | Reproduce each table from published measurements |

Only the operations owner writes scheduler requests or GitHub refs. Specialist commits stay local until reviewed. Use descriptive commits, a separate source snapshot for each release, fast-forward publication with an expected parent and remote readback. Publish milestone decisions, significant failures and a daily digest during active research. Keep private absolute paths, raw data, case-level predictions, task templates, credentials and checkpoints out of version control.

Use one 8-H100 worker per experiment, priority 4, maximum four including the running pilot. Check live allocations and queued LaLand work against the shared 32-H100 cap under a single lease. Charge profiling, validation, repeated attempts and saves. A missing or uncertain submission receipt blocks duplicate submission until reconciled. Keep the old standalone 524K launcher on hold. Do not access confirmation or test cases during development. No GPU submission from repository CI.

Test changes in their owning package with a single CPU thread. Use source and manifest verification, independent tests and a real hardware probe before sustained training. Do not edit live snapshots, move checkpoints out from under a worker, hide failures or use confirmation scores for selection.
