# Test whether a pure pointer hypothesis can recover the first token

## Motivation and scope

The [decomposition](../relay_alignment/COPY_MASS.md) at F2 step 2,048 gave a surprising result. On the 113 eligible related questions the mean conditional probability of the correct first token under the intermediate pointer reached about 0.9998. The mean unconditional probability of using the pointer at that slot was only about 0.0047. These are separate averages. The first zeroes out other vocabulary predictions by conditioning on using a pointer. The second determines how much that pointer contributes before its target probability is known. This observation changes the leading diagnosis from competition between records to competition with the vocabulary. Retain the previously specified [source intervention](SOURCE.md).

This is an exploratory method change informed by reused development results. Register the algorithm before evaluating its outputs. Do not alter the prior, trigger, addresses, decoder, budget, weights or test composition. Never access confirmation or test cases.

## Additional comparisons

Keep the original two soft hypotheses and all original contrasts. On active blocks, compare the same full ordinary channel A against **only the conditional pointer distribution** of channel B. Use the same initial weights of one half each and the same likelihood updates from previously emitted tokens within the current block. The additional channel has no vocabulary mass. The trained B gate is thus absent only in this hypothesis. Never reveal an answer, next token, target length, expected source, task identity, labels or an oracle route to the readout.

| Method | First hypothesis | Second hypothesis | Update |
|---|---|---|---|
| soft posterior | A | B | Causal posterior |
| commitment | A | Pointer from B | Causal posterior |
| fixed commitment | A | Pointer from B | Fixed weights |
| literal | A | Pointer from A | Causal posterior |

For an unavailable ID set the pure channel probability to **exactly zero**. This eliminates that hypothesis for the remainder of the same observed block. The deployed mixture always keeps a finite positive vocabulary component on finite model logits. No global update persists between blocks. Do not use the method on prefixes where the original two-page trigger is false. Restrict the proof to active blocks. The posterior variants retain a sequence loss at most log(2) nats above A by including A at half prior weight, including after a zero-probability event. The fixed mixture lacks this guarantee. Check numerical closure and the actual cost on all 60,416 ordinary targets. Isolate the first step from steps two onward. Include an independent dense conditional oracle for all emissions. The mathematical bound is relative to the same adaptive route throughout, with no guarantee relative to native retrieval.

Primary exploratory contrast is commitment minus the prior soft posterior on exact four-token answers for the same 128 related questions, including all routing failures. Report the matched literal and fixed controls. Use identical 2,048-step F2 and F1 readers, with whole-document uncertainty per the [protocol](PROTOCOL.md). Pair the natural text results against both the ordinary reader A and the soft posterior. Recheck the same commitment and fixed commitment in the independent synthetic crossover design, keeping its original addressing for every comparison. Report preexisting soft and literal controls and confidence on every negative family. A positive result on an already examined linked panel can only motivate an independent test. Do not claim general reasoning from a specialized copy operation.

Count the operations transparently. The commitment method can use one ordinary vocabulary projection, one additional 32-way alignment and a single posterior scalar per active decoder block. It still needs candidate detection and two sequential posting probes. The research implementation computes multiple controls and verifies every intervention. Its wall time does not measure a production implementation.
