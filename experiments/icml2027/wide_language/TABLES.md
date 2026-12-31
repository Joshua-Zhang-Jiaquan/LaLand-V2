# Ordinary language modeling during longer training

All models use the same 256 development documents. The long scoring window always ends at 16,384 tokens. Positive loss differences favor the left reader. Changes compare the difference with the stated earlier step. Extra context gain measures the left reader’s additional improvement from 4K to 16K. Brackets show paired 95% intervals conditional on this training seed.

| Step | Training width | Earlier step | Readers | Left NLL | Right NLL | Right minus left | Change | Extra context gain |
|---:|---:|---:|---|---:|---:|---|---|---|
| [11,002](evidence/all-11002.json) | 131,072 | 10,882 | F2 vs F1 | 3.77416 | 3.79369 | +0.01953 [+0.01273, +0.02652] | +0.00150 [-0.00292, +0.00595] | +0.00065 [-0.00140, +0.00259] |
| [11,002](evidence/all-11002.json) | 131,072 | 10,882 | H2 vs H1 | 4.01997 | 3.93817 | -0.08180 [-0.09463, -0.06880] | +0.00621 [+0.00071, +0.01161] | +0.00331 [+0.00045, +0.00613] |
| [11,002](evidence/all-11002.json) | 131,072 | 10,882 | H1 vs F2 | 3.93817 | 3.77416 | -0.16401 [-0.18382, -0.14317] | -0.00458 [-0.00992, +0.00078] | -0.00918 [-0.01276, -0.00564] |
| [11,008](evidence/all-11008.json) | 131,072 | 11,002 | F2 vs F1 | 3.77030 | 3.79051 | +0.02021 [+0.01328, +0.02710] | +0.00068 [-0.00119, +0.00247] | +0.00083 [-0.00117, +0.00270] |
| [11,008](evidence/all-11008.json) | 131,072 | 11,002 | H2 vs H1 | 4.01622 | 3.93410 | -0.08212 [-0.09504, -0.06939] | -0.00032 [-0.00279, +0.00219] | +0.00298 [+0.00022, +0.00573] |
| [11,008](evidence/all-11008.json) | 131,072 | 11,002 | H1 vs F2 | 3.93410 | 3.77030 | -0.16380 [-0.18385, -0.14272] | +0.00021 [-0.00208, +0.00256] | -0.00966 [-0.01297, -0.00647] |
| [11,136](evidence/all-11136.json) | 131,072 | 11,002 | F2 vs F1 | 3.75075 | 3.76498 | +0.01423 [+0.00724, +0.02123] | -0.00530 [-0.01007, -0.00078] | +0.00119 [-0.00067, +0.00305] |
| [11,136](evidence/all-11136.json) | 131,072 | 11,002 | H2 vs H1 | 3.99548 | 3.90854 | -0.08694 [-0.09972, -0.07417] | -0.00514 [-0.01027, +0.00014] | +0.00316 [+0.00019, +0.00625] |
| [11,136](evidence/all-11136.json) | 131,072 | 11,002 | H1 vs F2 | 3.90854 | 3.75075 | -0.15779 [-0.17772, -0.13686] | +0.00623 [+0.00039, +0.01199] | -0.00894 [-0.01285, -0.00508] |
| [11,264](evidence/flat-11264.json) | 131,072 | 11,002 | F2 vs F1 | 3.73137 | 3.74873 | +0.01736 [+0.01041, +0.02423] | -0.00217 [-0.00706, +0.00246] | +0.00063 [-0.00130, +0.00247] |
| [11,392](evidence/flat-11392.json) | 131,072 | 11,002 | F2 vs F1 | 3.72855 | 3.74297 | +0.01442 [+0.00722, +0.02134] | -0.00512 [-0.01075, -0.00007] | +0.00049 [-0.00170, +0.00243] |
| [11,394](evidence/flat-11394.json) | 131,072 | 11,002 | F2 vs F1 | 3.72807 | 3.74246 | +0.01439 [+0.00723, +0.02123] | -0.00514 [-0.01073, -0.00011] | +0.00041 [-0.00178, +0.00238] |

The [full receipts](pins.json) also cover the first slot of every 32-token block, the other slots and the four domain means. These repeated development observations are exploratory.
