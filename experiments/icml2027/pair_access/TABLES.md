# Prediction from two selected raw pages

[Design](DESIGN.md) · [Method and reproduction](README.md)

The lexical lookup selected both requested pages on **768/768** generated fitting rows. Five linear heads took one full-batch gradient step from zero on all 96 vocabulary IDs. The five masking controls reused fitted heads. Every row counts, including any misses.

NLL is in nats per answer. Strict counts rows where the correct answer outranks the other binary answer. Greedy uses all 96 IDs. Complete requires every greedy answer in a group to be correct. Complete strict applies the strict rule to every row. A group contains four assignments at two records or all 16 questions and assignments at four records.

## Two records at 640

Both pages selected on 96/96 rows.

| Head | NLL | Greedy | Strict | Complete | Complete strict |
|---|---:|---:|---:|---:|---:|
| Aligned pairs | 3.065103 | 96/96 | 96/96 | 24/24 | 24/24 |
| Additive | 2.861883 | 48/96 | 0/96 | 0/24 | 0/24 |
| Pairs across offsets | 2.792859 | 96/96 | 96/96 | 24/24 | 24/24 |
| Additive across offsets | 0.731907 | 48/96 | 0/96 | 0/24 | 0/24 |
| Shift second page | 4.470105 | 48/96 | 0/96 | 0/24 | 0/24 |
| Pairs, first hidden | 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |
| Pairs, second hidden | 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |
| Pairs, both hidden | 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |
| Additive, first hidden | 3.692208 | 48/96 | 0/96 | 0/24 | 0/24 |
| Additive, second hidden | 3.693644 | 48/96 | 0/96 | 0/24 | 0/24 |

## Two records at 1,280

Both pages selected on 96/96 rows.

| Head | NLL | Greedy | Strict | Complete | Complete strict |
|---|---:|---:|---:|---:|---:|
| Aligned pairs | 3.065103 | 96/96 | 96/96 | 24/24 | 24/24 |
| Additive | 2.861883 | 48/96 | 0/96 | 0/24 | 0/24 |
| Pairs across offsets | 2.792859 | 96/96 | 96/96 | 24/24 | 24/24 |
| Additive across offsets | 0.731907 | 48/96 | 0/96 | 0/24 | 0/24 |
| Shift second page | 4.470105 | 48/96 | 0/96 | 0/24 | 0/24 |
| Pairs, first hidden | 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |
| Pairs, second hidden | 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |
| Pairs, both hidden | 4.564348 | 0/96 | 0/96 | 0/24 | 0/24 |
| Additive, first hidden | 3.692208 | 48/96 | 0/96 | 0/24 | 0/24 |
| Additive, second hidden | 3.693644 | 48/96 | 0/96 | 0/24 | 0/24 |

## Four records at 1,280

Both pages selected on 192/192 rows.

| Head | NLL | Greedy | Strict | Complete | Complete strict |
|---|---:|---:|---:|---:|---:|
| Aligned pairs | 3.059617 | 192/192 | 192/192 | 12/12 | 12/12 |
| Additive | 2.862009 | 96/192 | 0/192 | 0/12 | 0/12 |
| Pairs across offsets | 2.781309 | 192/192 | 192/192 | 12/12 | 12/12 |
| Additive across offsets | 0.733556 | 96/192 | 0/192 | 0/12 | 0/12 |
| Shift second page | 4.473500 | 96/192 | 0/192 | 0/12 | 0/12 |
| Pairs, first hidden | 4.564348 | 0/192 | 0/192 | 0/12 | 0/12 |
| Pairs, second hidden | 4.564348 | 0/192 | 0/192 | 0/12 | 0/12 |
| Pairs, both hidden | 4.564348 | 0/192 | 0/192 | 0/12 | 0/12 |
| Additive, first hidden | 3.689108 | 96/192 | 0/192 | 0/12 | 0/12 |
| Additive, second hidden | 3.696934 | 96/192 | 0/192 | 0/12 | 0/12 |

## Query changes on fixed archives

Changing one name flips the correct answer. Changing both preserves it. Flip counts show changes in the greedy ID. Both correct requires correct answers at both endpoints. The first two columns count complete sets of four at fixed question or fixed archive. Edges overlap within each layout.

| Head | Question | Archive | One name, flips | Both correct | Two names, flips | Both correct |
|---|---:|---:|---:|---:|---:|---:|
| Aligned pairs | 48/48 | 48/48 | 192/192 | 192/192 | 0/96 | 96/96 |
| Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Pairs across offsets | 48/48 | 48/48 | 192/192 | 192/192 | 0/96 | 96/96 |
| Additive across offsets | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Shift second page | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Pairs, first hidden | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 0/96 |
| Pairs, second hidden | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 0/96 |
| Pairs, both hidden | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 0/96 |
| Additive, first hidden | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Additive, second hidden | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |

## Interpretation

A raw pair table can rank the right ID first yet have worse NLL than a model concentrating probability on two tokens. A single update can leave substantial mass on the other 94 IDs. Feature scale affects NLL. An answer tie fails the strict check. Greedy ties go to the lowest ID, so a tie between the two leading answers can score half correct. With either page hidden, the pair head has no features and ties all 96 IDs, giving zero correct by construction.

These reused layouts test access to a fixed binary vocabulary and format. The raw readout bypasses the learned writer, recurrent state and decoder. Scores cannot establish generalization to unseen values, better language modeling or faster inference.

All 1,152 ordered selections were cross-checked against a chronological scan. Extra causal controls covered seven quartets. CPU selector with PyTorch 2.8.0a0+5228986c39.nv25.06.

Aggregate SHA-256 `56e37c5ae10e354f42188421403e74e16c783df5fa778f5b5990f7f35d329856`
