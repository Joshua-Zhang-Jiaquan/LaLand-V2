# Does the second state update help at inference?

The [S17 versus S21 training comparison](../../../results/icml2027/screens/STATE.md) showed a 0.70% lower 16K causal loss for the trained local loop at equal positions. That comparison changed the initialization of some shared weights. At the first time crossing the early answer ranking also reversed. The frozen eight-step extrapolation found little additional gain. Here we isolate what the existing two-step model does at inference with the same weights and retrieved pages. The development panel and original results are already known. Register this diagnostic before evaluating the new interventions.

## Fixed intervention

Use [S21](../../../results/icml2027/screens/s21-local-s42.json), seed 42, step 512, with 200,198,305 parameters. Its SHA-256 is `41b6c70afca09808fa41629e0757094414f9860b2ddaff057bb9dc9f690cc486`. Use CPU BF16 inference, one thread per process, and the original local, deterministic, tied state cell. No optimization, auxiliary teacher, post hoc copy reader, gate, change to the learned pointer, new data or alternative page search. Keep the original four masked token passes in every condition.

Prepare each boundary once. Use the same prefix plan `P`, history, rotary position, exact bank, additive background, first lexical page, companion, recent page and pointer inputs. Let `z0` be the native projection of the prefix plan plus the projection of the mean of valid exact values. Let `z1` and `z2` be the successive outputs of the trained cell, each conditioned on `z0`. Write `A(z)` for the trained output projection of the normalized state. Compare these plans.

| Name | Plan supplied to the decoder | Removed at inference |
|---|---|---|
| bypass | `P` | Entire state residual |
| project | `P + A(z0)` | Both iterative updates |
| one | `P + A(z1)` | Second update |
| two | `P + A(z2)` | Nothing |

Use the same native local trajectory for all four plans. No counterfactual plan can affect later prefix commits. Reproduce the native one- and two-update plans independently on generated examples. Verify the trained two-update predictions against the ordinary CPU scorer on an initial case in each panel and language or domain. Treat a discrepancy as a reason to investigate before pooling. These duplicate checks do not enter the comparison. Preserve the attention and clean-prefix masks, tie handling, four reveals, exact scoring IDs and causal conditioning. Check plan invariance under a change to the current or later clean blocks in generated examples. Verify weights, checkpoint provenance, ordered document identities, four complete conditions and independent packet digests before reporting any contrast.

## Outcomes

The primary diagnostic is **two minus one in mean causal NLL at 16,384 positions**. A negative upper 95% endpoint supports a benefit on this fixed panel. A positive lower endpoint supports harm. A crossing or touching interval leaves the sign unresolved. Also report two minus project, two minus bypass, one minus project and project minus bypass. Use these exact signs for every outcome. Lower NLL and higher accuracy are favorable. This exploratory comparison cannot establish how a differently trained one-step system would fare.

* Score 256 ordinary development documents, 64 per English, Chinese, math and QA domain. Score exactly the same 256 suffix tokens at 4,096 and 16,384 positions. Keep batches of two in registered domain and document order. Report full NLL per token, first-slot NLL across the eight blocks and the paired short-minus-full shifts. Record the RMS of the bypass plan, then of the project-minus-bypass, one-minus-project and two-minus-one differences. Compute each RMS across slots and hidden coordinates in FP64 from the actual decoder inputs, then take equal means over blocks and documents.
* For the 32 established linked documents, generate all 512 answers from the original clean prefixes. Each block is a separate greedy generation with the usual reveal order. Score 3 or 4 answer tokens as specified by the original annotations. Report exact match, top first-token accuracy before revealing any answer and causal NLL per answer token, overall and by language and task.
* Use the existing 20 single-key trials in each language. Apply intact and removed evidence on the same query and four-token answer. Report the same metrics and intact minus removed per language and overall. A rollout through a sequence of self-generated answers is outside this diagnostic.

## Uncertainty and limits

Use 10,000 paired draws of whole documents within strata with replacement. Start a fresh NumPy PCG64 stream seeded with 20261230 for each panel. Draw shapes are `(4,10000,64)` for ordinary domains, `(8,10000,4)` for linked language by task in language-major order and `(2,10000,20)` for single-key languages. Preserve conditions, lengths, layouts and repeated questions together. Divide summed loss by total scored tokens within each draw. Use linear 2.5th and 97.5th percentiles. Check reported contrasts and intervals against a separate direct calculation on sealed values. These marginal intervals omit training randomness. Report even very small or unfavorable effects.

The bypass and truncated computations were never separately trained here. A low RMS change can accompany a meaningful score change and a large change can be irrelevant. Any conclusion concerns this frozen local reader only. It supplies no matched training cost, persistent carry, decoder comparison, long-distance proof or new eligibility for the 38-arm ranking. Keep locked panels, held standalone testing, scheduling and active training unchanged.
