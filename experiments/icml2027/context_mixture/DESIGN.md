# A causal mixture of context lengths from saved suffix scores

## Decision fixed January 1, 2027

This is an exploratory development diagnostic for cycle four. The 65K and 131K reports, the 262K profile, and the F1 and F2 endpoint means at 262K are known. The motivation is that extra history helped 13 of 40 F2 histories at that endpoint, yet increased mean loss. No 524K development results or case-level mixture estimates have been seen. Freeze this specification before calculating them. Keep all eight stops, all four readers, and the original training, checkpoint, selection and resource rules unchanged.

## Predictor

For one **fixed** reader, start each 256-token scored suffix with prior mass 1/2 on a 4,096-position view and 1/2 on the native view. Both include the same targets. Maintain both conditional predictors on the same accepted history. Before token t, average their distributions with weights proportional to their likelihoods on the already observed targets 1 through t−1. After observing that token, update the weights. Restart only at a new suffix. No oracle choice, label from the future, fitted hyperparameter or accuracy substitution can enter the predictor.

For mean losses S and L in nats per target, the mixture loss is

    M = min(S, L) + [log(2) − log(1 + exp(−256 |S − L|))] / 256.

The identity follows by telescoping the sequential predictive likelihood. It uses the two logged means to reconstruct the sequence likelihood to their stored precision. It requires neither token logits nor a new model pass for this analysis. The hindsight minimum is a descriptive lower bound for choosing one fixed view per suffix. The causal predictor pays at most log(2)/256 nats per token above it. It is different from averaging per-token losses or averaging probabilities at a constant weight on every step.

## Measurements

Use the [verified panels](../window_gain/DESIGN.md) at steps 8,954, 10,882, 11,002, 11,394, 11,514, 11,650, 11,770 and 11,778, each only when all four readers are available. Bind public evidence and privately replay each development input as in [the within-width analysis](../within_width/README.md). The main panel has 20 constructed English and 20 constructed Chinese histories. Keep the ordinary 16K control separate with 64 histories in each of four domains. Exclude all injected tasks, training examples, confirmation and sealed data. Use the same model for both context lengths. Never combine checkpoints or readers into a deployed ensemble.

The primary endpoint is F2 at step 11,778 on the constructed histories. Use one family of three contrasts for each panel and stop, in this order.

1. F2 short loss minus F2 mixture loss.
2. F2 full loss minus F2 mixture loss.
3. The gain in item 1 minus F1's analogous gain.

Use 10,000 shared, stratified document bootstrap draws, NumPy PCG64 seeded at 42, with replacement within domain, equal domain weights, preserving the verified order. Report paired percentile intervals and simultaneous bands formed by the 95th percentile of the maximum absolute centered error across the three contrasts. Require positive simultaneous lower bounds on 1 and 2 for an advantage over both fixed views. Require all three for greater gains with the trained second reader. Interpret each stop conditionally. The bands do not cover repeated stages, panels or seeds.

For each reader report means for S, L, M and the hindsight minimum, average excess over that minimum, gain over each fixed view, per-domain gains, strict win, loss and tie counts versus the short view, median gain and the residual gain after removing the three largest improvements. Remove three histories in total, keeping all other weights equal, even if fewer than three are positive. Record how many weighted tokens are evaluated. This sensitivity check is descriptive.

## Cost and claims

The native reader and short reader share parameters but their states and conditional predictions differ. Online use ordinarily requires both paths, another short prefill and extra decoding work. The mixture may benefit from discounting distracting context without extracting information hundreds of thousands of tokens away. Neither a positive gain nor the deterministic bound establishes an efficient implementation, evidence use beyond 262K, a causal role for a specific circuit or superiority to a larger model. Keep the [distant evidence intervention](../remote_endpoint/DESIGN.md) and the [sparse index comparison](../short_reader_262/DESIGN.md) separate.
