# One pair of pages for retrieval and copying

**The protected pair plus a raw-ID reader recovered 363 of 512 linked answers.** S17 alone recovered 235. Changing only the route lost 25 span answers. Adding the ID reader with that route restored all 25 and recovered 119 answers about indirectly related keys. None of the four systems solved an arithmetic question.

This is a paired, exploratory CPU BF16 experiment at 16,384 positions, using the same frozen step-512 S17 model and existing development questions. No new optimizer steps. The native model already has a learned pointer. The extra reader uses a selector fitted on training records and mixes ID probabilities at half strength in the first four slots of each block. The protected route preserves the first lexical page and may replace its companion. Each condition supplies the same history to attention, the learned pointer and the optional ID reader. [Design and source identities](../../../experiments/icml2027/shared_dev/README.md) · [Paired results](shared-generation.json) · [Transitions](shared-transitions.json) · [Verification](../../../experiments/icml2027/shared_results/README.md).

## Which part matters?

| Route and output | Span / 128 | Updates / 128 | Related / 128 | Math / 128 | Exact / 512 | First ID / 512 | Causal answer NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical, S17 | 122 | 113 | 0 | 0 | 235 | 325 | 3.0220 |
| Lexical, S17 + IDs | 124 | 120 | 0 | 0 | 244 | 264 | 3.2692 |
| Protected, S17 | 97 | 113 | 0 | 0 | 210 | 321 | 2.4839 |
| Protected, S17 + IDs | 124 | 120 | 119 | 0 | 363 | 380 | 1.2344 |

First ID counts the top prediction at the first slot before any answer tokens are revealed. Exact counts a complete generated answer. Exact answers increased by **25.00 percentage points** from lexical S17 to protected S17 + IDs, paired 95% interval [23.63, 26.56]. On the first question in each document the four counts were 15, 15, 13 and 23 of 32. The 512-answer comparison gained 129 answers and lost one update. Exact generation and likelihood can move in opposite directions. On the original lexical pair the extra reader gained nine exact answers but increased causal answer NLL by 0.2473 nats.

| Paired difference | Exact change in points [95% interval] | Answer NLL change in nats [95% interval] |
|---|---:|---:|
| Protected − lexical with S17 alone | −4.88 [−6.64, −3.71] | −0.5380 [−0.7582, −0.3532] |
| IDs − S17 output on lexical route | +1.76 [+0.59, +2.93] | +0.2473 [+0.2264, +0.2674] |
| IDs − S17 output on protected route | +29.88 [+27.93, +32.03] | −1.2495 [−1.3394, −1.1677] |
| Protected − lexical with IDs | +23.24 [+22.27, +24.22] | −2.0349 [−2.3067, −1.8161] |
| Difference of the two ID effects | +28.12 [+26.56, +30.08] | −1.4968 [−1.5888, −1.4138] |

The positive interaction measures dependence on the candidate pages. Its two components have a direct interpretation. The 119 extra indirect recoveries required both interventions. The other 25 come from restoring the span answers lost when the route was changed. The ID reader on the protected route gained 154 and lost one versus protected S17. All ratios use matched rows. Causal NLL is weighted by answer tokens. The percentile intervals use 10,000 paired resamples of the 32 documents within language and task. Each document has 16 questions. The intervals exclude training-seed variation and carry no multiple-comparison adjustment. The CPU protected score of 210 agrees with the [earlier CPU replay](CONDITIONAL.md#independent-cpu-bf16-generation). The distinct H100 panel reported 209.

## Sharing preserves the exact outcomes but changes likelihood

The earlier [two-search reader](SELECTOR.md) kept the neural pair lexical and let the raw-ID reader retrieve a different protected pair. Using one protected pair for both gave the same **binary correctness** for each of the 512 questions and 240 single-key presentations. This does not imply identical generated strings on errors. The shared implementation increased linked causal NLL by 0.04191 nats [0.03058, 0.05443] relative to the two-search reader. The protected choice changed the companion for 164 of 512 questions and 55 of 240 key presentations.

Across 40 original key cases, either route with ID copying recovered 40. Both recovered zero with evidence removed. S17 alone recovered four with either route and zero after removal. Net improvement was 90 points [80, 97.5]. With copying, both routes also got 40 of 40 for latest, unrelated, shifted-source and earlier-query variants separately. These six presentations reuse the same 40 cases. **The protected route adds no net original single-key benefit over copying on lexical pages.** Neither this result nor the indirect success demonstrates transfer to longer or unfamiliar formats.

## Resource cost and failure of the abstention gate

Both routes issued 512 index queries, prepared 512 banks and read 1,536 key pages, 1,536 value pages and 1,024 ID pages across the linked panel. No second pointer lookup occurred. The protected index still consumed 21,484 extra bridge postings and 4,781 frequency reads on top of 31,744 lexical postings. Peak index payload per row rose from 6 to 8 MiB. The protected ID archive reserved 2 MiB per row while using 65,408 bytes at peak. These are logical counters. No accelerator timing follows from shared retrieval.

The [training-fitted gate](CALIBRATION.md) accepted **zero of 752 blocks**. Its [verified comparison](copy-calibration-generation.json) therefore matched protected S17 at 210/512, forgoing all 119 indirect gains. It made its decisions from the prefix before inspecting outcomes. No threshold was refitted. The independent training-only [signature experiment](SIGNATURE.md) remains separate.

Nine of 752 native observations exceeded the original 0.00001-nat guard. The largest native mass-bound excess was 0.00004054 nats. All reconstruction and bound checks passed the [documented 0.001-nat tolerance](../../../experiments/icml2027/shared_dev/README.md#numerical-audit). The native neural scores reproduced all 752 original scores. The paired aggregate and gate review each matched byte for byte across two independent replays. An independent direct-index calculation reconstructed all 495 published paired intervals in the generation comparison twice.

**Decision.** Retain the experiment as a diagnostic. The ordinary-text cost of the shared reader is pending. The earlier two-search reader raised natural text loss. Neither the additional reader nor its gate changes screen eligibility, the 38-arm roster or the training plan. Confirmation and test remain sealed.

## Selective copying

The [paired signature comparison](../../../experiments/icml2027/signature_dev/README.md#generated-answers) used both rules calibrated after the earlier affine experiment. The frozen lookup reached 276/512 linked answers on the protected pair, between neural alone at 210 and always mixing at 363. Affine activation remained zero. The largest gain over the neural arm came on related-key questions.
