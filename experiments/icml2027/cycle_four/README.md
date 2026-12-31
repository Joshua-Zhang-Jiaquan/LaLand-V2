# Round four · Evidence changes on the second read

The [previous 200M tests](../../../results/icml2027/cycle-three/README.md#four-extensions-at-2048-updates) recovered repeated spans with a single aligned read. Running the whole latent update twice increased text loss. This round asks whether the *change in evidence* under a new query improves the first estimate.

## Method

The first pass is unchanged. Read the same corrected linear state and the same retrieved pages using a query from the first estimate. Compute the differences in normalized linear content, exact evidence content and historical slot scores. Add these differences to the first latent state and pointer logits through the three existing gates with a second-pass logit offset of −3. At a zero gate logit this starts at 4.74%. An unchanged query contributes zero. The second pass adds no cell invocation, parameters, historical search, or archive write. Disabling feedback recovers single-read computation.

The two main runs are F2 (flat) and H2 (separate high and low modules). F1 and H1 preserve the corresponding first readers for paired measurement. Each model contains 200,693,283 parameters and uses the same training order, single initialization seed 42, learning-rate horizon and data releases. All four start from scratch. No seed sweep, diffusion branch, confirmation, or scale transfer is part of this round. The external target remains [Qwen3.5-4B](../qwen4b/README.md).

## Training contract

Each model targets **10,000,000,000 positions** over one continuous curriculum, counting each physical row once. A hardware stop and any clean resume are parts of that run. The four models consume the same training data, so 40B aggregate positions would still represent one 10B training stream.

| Context | Profile through update | Stage end | Cumulative positions |
|---|---:|---:|---:|
| 16,384 | 120 | 8,834 | 4,631,290,880 |
| 65,536 | 8,954 | 10,882 | 6,778,774,528 |
| 131,072 | 11,002 | 11,394 | 7,852,516,352 |
| 262,144 | 11,514 | 11,650 | 8,926,258,176 |
| 524,288 | 11,770 | 11,778 | 10,000,000,000 |

The 16K stage ends with 16 rows of 15,936 tokens. Each width requires 20 warmup updates and 100 measured updates. Restore and replay the second update, check the optimizer, all eight ranks and gradients, and use the registered [development gates](LAYOUT.md). Require at least 14/20 regions and 2/20 net answers per language and at most 2% short-context NLL regression per domain. A blocked run cannot advance by adding time. Confirmation and test cases remain sealed.

The round needs **at least 500 aggregate training H100-hours** before a method conclusion. Sum the synchronized seconds of credited global optimizer updates times eight divided by 3,600. Count credited training during profiling once. Exclude discarded replay, validation, waits, failed attempts and I/O from that floor. All billed time still counts against the 7,500 H100-hour ceiling. Under the existing ledger, 16K and 65K charge the screen budget, 131K and 262K charge the finalist budget, and 524K charges the reserve. Each phase must fit its own remaining budget. The confirmation and transfer budgets are unchanged. The 32-H100 cap includes queued and restarting commitments.

The [operations entry point](../../../scripts/icml2027-cycle-four.py) stages a pinned commit, previews each wave, requires its exact digest at dispatch and reconciles active and completed receipts. Worker checkpoints use the private shared mount. The original ledger retains the common dispatch lease. Each new stop must follow the previous verified boundary. Monitor operations report cost and progress only. The spend floor, target length and passing all gates are necessary for review. A single seed cannot demonstrate reproducibility.

## Following the pinned release

The [host supervisor](../../../scripts/icml2027-cycle-four-follow.py) loads the worker packages from the original b457a51 checkout on PYTHONPATH. Run this script from the reviewed host tree with the original checkout as the working directory. The host verifier checks 200,693,283 parameters and 200,526,883 trainable parameters independently. The AR decoder and lexical router leave the time embedding and two learned routing projections frozen. The earlier endpoint comparison assumed all parameters were trainable. The host also persists terminal scheduler receipts under the shared lease, since the capacity view only observes closures.

Use `--from-steps` to monitor an admitted wave. Explicit `--advance-through` permits the next checked stages up to that inclusive stop. The supervisor verifies the release, receipts, evidence and remaining budget at every stage, skips held workers and stops on ambiguous submissions. Only an existing clean pause permits a continuation at the same width. It cannot start a new model or grant promotion.
