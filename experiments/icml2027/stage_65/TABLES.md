# What did the 65K stage teach the four readers?

The four models finished step 10,882 with 6,778,774,528 training positions each. Every comparison uses seed 42 and the same data order. The panels below have different populations and units. Brackets show paired 95% intervals over examples within domains.

## Ordinary prediction improved at both lengths

Each reader processed another 2,147,483,648 positions after step 8,834. Progress means earlier minus later NLL in nats per target. Context gain subtracts the 16K loss from the 4K loss. A positive change in gain means the longer input improved more. All scores use the same 256 terminal tokens of 256 reused development documents.

| Reader | Final 16K NLL | 4K progress | 16K progress | Gain change | Final context gain |
|---|---:|---:|---:|---|---|
| F1 | 3.80475 | 0.20154 | 0.20483 | +0.00329 [+0.00113, +0.00553] | +0.00175 [-0.00681, +0.01194] |
| F2 | 3.78672 | 0.20324 | 0.20592 | +0.00268 [+0.00060, +0.00490] | +0.00250 [-0.00599, +0.01278] |
| H1 | 3.94615 | 0.24897 | 0.25989 | +0.01092 [+0.00703, +0.01519] | -0.00600 [-0.01478, +0.00453] |
| H2 | 4.03416 | 0.22453 | 0.23007 | +0.00554 [+0.00297, +0.00814] | -0.00499 [-0.01402, +0.00581] |

F2’s final advantage over F1 is +0.01803 [+0.01118, +0.02498] nats. The change in context gain for F2 relative to F1 is -0.00061 [-0.00278, +0.00170]. Every reader improved more at 16K, yet each final context interval spans zero. The additional exposure and the learning rate schedule changed together.

[Changes and sensitivity checks](../retained_context/evidence/step-10882.json) · [Cost at equal optimizer time](../cost_language/TABLES.md)

## Injected answers and natural continuations differ

On 40 constructed histories, the full input covers 65,536 tokens. The gain is 4K NLL minus full NLL on the same targets. The retrieval columns concern separate interventions on the backgrounds. Latest and stale count predictions after a revision. Removed counts exact answers after deleting the evidence.

| Reader | Full NLL | Gain vs 4K | Intact exact | Removed | Latest | Stale | Unrelated key |
|---|---:|---|---:|---:|---:|---:|---:|
| F1 | 4.58339 | -0.02081 [-0.03233, -0.01085] | 40/40 | 0/40 | 23/40 | 17/40 | 40/40 |
| F2 | 4.55613 | -0.02167 [-0.03488, -0.01089] | 40/40 | 0/40 | 25/40 | 15/40 | 40/40 |
| H1 | 4.79224 | -0.04003 [-0.05802, -0.02376] | 40/40 | 0/40 | 35/40 | 5/40 | 40/40 |
| H2 | 4.87711 | -0.03584 [-0.05015, -0.02311] | 40/40 | 0/40 | 33/40 | 7/40 | 40/40 |

F2 led F1 by +0.02726 [+0.00843, +0.04658] on the full input. Each reader nonetheless assigned the continuation lower average probability with the full input than with the 4K crop. The 40 histories can contain unrelated segments. The nearest injected evidence is only 3,660 positions away. The retrieval check alone cannot establish a gain from distant history.

[Window results](../window_gain/evidence/windows-10882.json) · [All eight admission checks](../gate_margins/DECISIONS.md)

## The 4K reference gap remains large

The reference comparison reuses 16 documents, four per domain, with 3,840 prefix tokens and 256 targets each. It reports bits per UTF-8 target byte. Lower values are better. Both cache policies apply the same continuation rule to each model.

| Model | Native | Fixed half copy | Online posterior | Native gap vs Qwen | Qwen wins |
|---|---:|---:|---:|---|---:|
| Qwen3.5-4B | 0.564480 | 0.574499 | 0.563194 | Reference | — |
| F1 | 1.333867 | 1.192438 | 1.193323 | +0.76939 [+0.64470, +0.94378] | 16/16 |
| F2 | 1.341217 | 1.197842 | 1.198773 | +0.77674 [+0.65842, +0.94866] | 16/16 |
| H1 | 1.378085 | 1.241240 | 1.242261 | +0.81361 [+0.70156, +0.95943] | 16/16 |
| H2 | 1.408770 | 1.253279 | 1.254287 | +0.84429 [+0.71792, +1.01175] | 16/16 |

Native F1 minus F2 is -0.00735 [-0.02686, +0.00405] bits per byte. This small panel does not resolve a difference between the two flat readers. The fixed copy rule worsens the reference score, which contributes to its narrower gap.

[All matched text results](../shared_stages/evidence/all-10882.json) · [Protocol](../shared_stages/DESIGN.md)
