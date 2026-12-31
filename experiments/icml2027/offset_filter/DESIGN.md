# Does tracking a continuing source improve causal prediction?

Locked December 31, 2026 before scoring this filter. This is a follow-up to the [published lexical comparison](../suffix_transfer/README.md). Earlier outcomes on these development documents are known. No new search, fitting, training, benchmark admission, parameter sweep or held-out access.

## Population and baseline

Use the registered F2 model at update 8,834, seed 42, and its existing 16K cue-reader log probabilities on all 236 development documents. Keep all 59 documents per domain and all 256 terminal targets, 60,416 positions per model. Use the same documents, targets, index and neural input for the matched single-read F1 as a secondary control. Verify each against its archived likelihoods, preceding public analysis and the independent posting scan. No synthetic revision prompts, future packets, confirmation or test cases enter selection. Report both complete arms.

The primary window is a 16K lexical index. The secondary index is a 4K crop with the same 16K neural probability. At each prediction the frozen lookup returns at most four previous successor positions in newest-first order. Keep only the postings with the longest matching cue, clipped at 16 tokens. Let W be this ordered set and U its uniform distribution over positions, pooling duplicate token IDs. With neural distribution P, the fixed expert is Q = (P + U) / 2. Also use the original posterior mixture of P and Q and a stateless mixture of P and U with copy probability 1/2 for match length four or 7/8 for longer matches. When no successor is present every policy uses P.

## One recurrent distribution over offsets

At the beginning of the 256 scored positions start with no mass. For every i in W set c(i) = 0.75 b(i−1), with missing offsets contributing zero. Carry only an immediately continuing source. Let C be the sum over W. Predict

    (1 − C) Q + sum_i c(i) point_mass(token[i]).

After scoring the accepted ID y, retain b(i) = [c(i) + (1 − C) / (2 |W|)] / p(y) if token[i] equals y, zero otherwise. Here p is the distribution just used to predict y. Clear all other offsets. Empty W clears the state. Carry through the 32-position block boundary. Never let the next ID affect selection, C or any current prediction.

Two matched-mass controls use the same causal history and C. Redistribute only the carried component either uniformly over W or entirely to the newest eligible position. Neither control updates its own trajectory. A difference in offsets without a difference in token distributions cannot count as a changed decision. The distinction matters when prior cues only identify one winner. Additional persistent state is bounded by four offsets and four scalar masses per stream, in addition to the existing index. No speed or memory benefit is inferred.

## Paired tests and stopping rule

Report control NLL minus offset-filter NLL in nats per target. On F2 with the 16K index, require **strictly positive** paired 95% lower limits against fixed Q, the original sequential posterior and the stateless strength rule before describing an improvement over simple baselines. Require positive lower limits against **both** matched-mass controls as well before attributing improvement to source identities. Gains against fixed Q alone can reflect copy calibration. Retain null effects and failures. If the gates fail, do not promote this policy on this panel. No retuning.

Use 10,000 paired whole-document resamples stratified by the four domains at seed 42, sharing draws across arms and policies. Report means with equal domain weights, first slots vs later slots for each primary contrast, frequency of active carry, disagreeing ties, changed probabilities after pooling, positive/negative/tied documents and leave-one-domain checks. Also report changes in benefit between 4K and 16K. These are pointwise exploratory intervals on repeated development data. Independent source tracking would still be a copying mechanism. It cannot establish reasoning, long-context transfer beyond 16K, evidence of a learned second query, or a benefit from diffusion.
