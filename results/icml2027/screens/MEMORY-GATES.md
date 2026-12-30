# When does count adjustment help?

[Protocol and verifier](../../../experiments/icml2027/gate_panel/README.md) · [Paired measurements](memory-gates.json) · [Six screen reports](README.md)

At equal exposure, removing count adjustment hurt additive memory much more than memory with both gates. The difference between those changes was **−0.2894 nats/token** with a paired 95% interval of [−0.3555, −0.2323]. For the jointly gated model alone, the loss change from removing adjustment was small enough that its interval included zero.

The [campaign](../../../experiments/icml2027/campaign/README.md) specified this interaction. All six runs used a hierarchy, diffusion decoder, exhaustive historical search and the same correction for surviving memory. Each used seed 42 and 268,435,456 training positions. Lower 16K text loss is better.

| Effect | Contrast | Change in 16K NLL | Paired 95% interval |
|---|---|---:|---:|
| Remove adjustment from additive memory | S12 − S08 | +0.3182 | [+0.2705, +0.3682] |
| Remove adjustment with both gates | S13 − S11 | +0.0288 | [−0.0013, +0.0543] |
| Add both gates with adjustment | S11 − S08 | −0.0123 | [−0.0308, +0.0067] |
| Add both gates without adjustment | S13 − S12 | −0.3017 | [−0.3568, −0.2523] |
| Change in the adjustment effect | (S13 − S11) − (S12 − S08) | −0.2894 | [−0.3555, −0.2323] |

## What changed when only one gate was active?

We examined this second comparison after seeing the runs. With adjustment, write gating alone lowered loss. Adding forgetting to that model changed loss by +0.0125, with an interval spanning zero. Forgetting on its own raised loss. Averaging over gate settings would hide this dependence.

| Effect | Contrast | Change in 16K NLL | Paired 95% interval |
|---|---|---:|---:|
| Enable forgetting alone | S09 − S08 | +0.1854 | [+0.1479, +0.2262] |
| Enable write gating alone | S10 − S08 | −0.0248 | [−0.0435, −0.0061] |
| Add write gating to forgetting | S11 − S09 | −0.1977 | [−0.2314, −0.1665] |
| Add forgetting to write gating | S11 − S10 | +0.0125 | [−0.0069, +0.0329] |
| Interaction | (S11 − S09) − (S10 − S08) | −0.1729 | [−0.2140, −0.1338] |

## Limits

All six recovered zero complete linked answers out of 512 and had zero net single-key recoveries. The interaction between adjustment and memory on 4K minus 16K loss was −0.0056 [−0.0552, +0.0534]. These results support keeping the adjustment for additive memory at this exposure. They do not establish an advantage in using distant information.

The 10,000 paired bootstrap draws resample documents within strata. Intervals are pointwise and cover document variability for this seed. The analysis has no role in naming finalists. Independent reconstructions agreed on SHA-256 `979dd8d6dded7f5fe8ce2f07ef6a3a1ea0410a809b99ba5c2b69339eaa43449c`.
