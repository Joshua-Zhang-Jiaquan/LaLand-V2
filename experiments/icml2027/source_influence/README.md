# How much of the prefix swap effect is damage from a mismatched history?

This exploratory analysis follows the [step 8,954 results](../source_65/README.md). It reuses future training members before their scheduled exposure and adds no model calls. The large Chinese domain estimate was visible before this analysis. The sensitivity estimates do not change the original primary comparison. They are unsuitable for choosing a training recipe.

Let S, M, L and W denote 4K, 16K, 65K and swapped 65K losses on exactly the same suffix. The first 61,440 tokens in W come from the reciprocal partner. The identity contrast separates into two observable terms.

```text
W − L = (S − L) + (W − S)
S − L = (S − M) + (M − L)
```

The first identity distinguishes gain over 4K from damage relative to 4K. The second isolates the added window above 16K. The 65K and 4K readers also differ in how they form the state and select pages. These are differences between complete predictions, without a causal attribution to a particular circuit.

## F2 with its trained pointer

| Nats per target | All 55 pairs | Positive pairs | Median pair | Omit seven Chinese pairs |
|---|---:|---:|---:|---:|
| W − L, prefix swap | +0.03819 [+0.01489, +0.06721] | 40 | +0.01276 | +0.02150 [+0.01205, +0.03228] |
| S − L, gain over 4K | +0.02120 [−0.00168, +0.04999] | 23 | −0.00571 | +0.00488 [−0.00404, +0.01567] |
| W − S, mismatched versus 4K | +0.01699 [+0.01278, +0.02130] | 47 | +0.01561 | +0.01662 [+0.01184, +0.02151] |
| S − M, gain to 16K | +0.02223 [−0.00085, +0.05058] | 24 | −0.00166 | +0.00368 [−0.00581, +0.01529] |
| M − L, further gain to 65K | −0.00103 [−0.02181, +0.01953] | 23 | −0.00220 | +0.00120 [−0.00333, +0.00610] |

Ignoring one pair at a time leaves the 4K-to-65K mean between +0.00860 and +0.02263. Omitting the Chinese group moves this estimate farther than dropping any individual pair. The possible gain above 16K is small and uncertain under either grouping. A 4K crop beats mismatched 65K histories on most pairs. This contributes to the observed swap penalty even when extending an intact history has uncertain value.

The live minus pointer-disabled **change in the swap contrast** is +0.03280 [+0.01011, +0.06070]. The same difference for the gain over 16K is +0.00233 [−0.01813, +0.02250]. These use paired differences before resampling. The frozen model was trained with its pointer, so removing it can alter calibration.

## Reproduction

[Full aggregate](step-8954.json) gives all four domain omissions, all deletion ranges, F1 controls, pointer interventions and cross-reader interactions. The resampling unit is one intact reciprocal pair in its original domain. Each 95% interval uses 10,000 stratified percentile draws with seed 42. A domain omission removes its columns from every draw and renormalizes over retained pairs. The intervals describe this selected inventory. There is no multiple-comparison adjustment or inference across training seeds.

```bash
python -B -m source_influence.analysis --folder "$PRIVATE" > influence.json
cmp influence.json source_influence/step-8954.json
```

The private input must be the original authenticated archive described in the [continuous diagnostic](../source_65/README.md). Two runs matched byte for byte. The verifier repeats the 216 original intervals, compares the overlapping means and bounds with the original implementation and tests both decompositions on every pair.
