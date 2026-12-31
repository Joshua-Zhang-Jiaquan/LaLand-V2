# Does the readout follow a revised value or just the first page?

At update 2,048, F2 solved all 40 intact bindings in the fourth development panel. On the version with a later write, it emitted the old value 18 times. The linked control and the direct binding trials have different prompts and distances. This exploratory study tests whether the reader can use relative age once it already has both pages. A newer statement is not necessarily true, authoritative or relevant.

## Rule fixed before inspecting the addresses

Preserve the native lexical index, every candidate score, the selected pair as a set, the corrected linear state definition, the K/V budget, the copy head, and all weights. Two completions compete when each selected historical page contains the last four visible token IDs **exactly once**, followed by another ID on that page. Ignore matches ending at the page boundary. The rule uses only the existence and uniqueness of a cue. It never compares the words following either occurrence or the unseen answer. Any missing page or ambiguous match retains the original order. The cue length is the one used for [natural-text stratification](../remote_cues/DESIGN.md).

* Native uses the original rank order.
* Later places the newer of the two pages first on eligible blocks.
* Earlier places the older one first on those same blocks.

The intervention includes both the pointer's learned source offsets and its access to the prepared K/V and latent state. Do not interpret a change as a pure effect on the pointer. A training or deployment proposal would also have to address cases where the question requires the original statement.

## Decisions and checks

1. Run the routing rules before any neural intervention. Use the same 49,152 training queries, 40 repeated-key development trials in all four conditions and 1,888 ordinary 16K prediction blocks from the same 236-document panel. Retain all examples. Report how often the ranking changes and whether the latest binding comes first. For training, also report all direct hits, wrong-first movements and first-question counts. The role labels are for scoring only.
2. If Later would change at least one of the 40 updated trials, measure native, Later and Earlier for every eligible revision on the frozen F2 step-2,048 model. Use a single shared writer prefix, strict autoregressive decoding of all four output IDs and no privileged choice of response. For an unchanged ordered pair the answer must be identical. Retain the original GPU result separately and check CPU agreement on all 40 native revision trials. Summarize paired exact and stale changes by language. Bootstrap whole documents separately within each language at seed 42 for 10,000 draws. For off-path changes in any other condition, require a direct numerical measurement on every changed prompt.
3. Check the same intervention on ordinary 16K language targets wherever it changes the address order. Report mean loss change over **all** 60,416 targets with pointer on and off. If no block changes, the effect on this panel is exactly zero by construction. The measurement is descriptive and subject to prompt layout and repeated development use. Keep the separate conflict inventory, confirmation, test sets and ongoing trainers untouched.
