# Causal context mixture on saved development scores

All gains are in nats per target. Positive values favor the mixture. The last comparison subtracts F1’s gain over 4K from F2’s. Brackets give 95% simultaneous bands within one panel and step. W/L/T compares F2 with its 4K view. The last column removes the three largest gains over 4K.

## Constructed histories · 40 packed rows

| Step | Full view | F2 mixture | Gain over 4K | Gain over full | Extra gain vs F1 | W/L/T | Omit three |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [8,954](evidence/step-8954.json) | 65,536 | 4.90982 | -0.00044 [-0.01480, +0.01392] | +0.02945 [+0.01509, +0.04380] | +0.00069 [-0.01367, +0.01505] | 12/28/0 | -0.00148 |
| [10,882](evidence/step-10882.json) | 65,536 | 4.53422 | +0.00024 [-0.01103, +0.01151] | +0.02191 [+0.01064, +0.03318] | -0.00010 [-0.01137, +0.01117] | 12/28/0 | -0.00097 |
| [11,002](evidence/step-11002.json) | 131,072 | 4.55159 | +0.00138 [-0.01064, +0.01340] | +0.02417 [+0.01215, +0.03619] | +0.00038 [-0.01164, +0.01240] | 12/28/0 | -0.00047 |
| [11,394](evidence/step-11394.json) | 131,072 | 4.54117 | +0.00065 [-0.01001, +0.01130] | +0.02305 [+0.01240, +0.03371] | -0.00008 [-0.01074, +0.01058] | 14/26/0 | -0.00048 |
| [11,514](evidence/step-11514.json) | 262,144 | 4.53124 | +0.00144 [-0.01080, +0.01368] | +0.02877 [+0.01654, +0.04101] | +0.00061 [-0.01163, +0.01284] | 10/30/0 | -0.00097 |
| [11,650](evidence/step-11650.json) | 262,144 | 4.46845 | +0.00198 [-0.01022, +0.01418] | +0.02768 [+0.01548, +0.03988] | +0.00061 [-0.01159, +0.01281] | 13/27/0 | -0.00058 |

## Ordinary control · 256 packed rows

| Step | Full view | F2 mixture | Gain over 4K | Gain over full | Extra gain vs F1 | W/L/T | Omit three |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [8,954](evidence/step-8954.json) | 16,384 | 3.93453 | +0.01636 [+0.00825, +0.02447] | +0.01527 [+0.00716, +0.02338] | +0.00013 [-0.00798, +0.00824] | 112/144/0 | +0.01083 |
| [10,882](evidence/step-10882.json) | 16,384 | 3.77326 | +0.01595 [+0.00818, +0.02372] | +0.01345 [+0.00568, +0.02122] | +0.00051 [-0.00726, +0.00828] | 125/131/0 | +0.01067 |
| [11,002](evidence/step-11002.json) | 16,384 | 3.76016 | +0.01523 [+0.00774, +0.02272] | +0.01400 [+0.00651, +0.02149] | +0.00031 [-0.00718, +0.00781] | 123/133/0 | +0.01005 |
| [11,394](evidence/step-11394.json) | 16,384 | 3.71425 | +0.01450 [+0.00740, +0.02160] | +0.01381 [+0.00671, +0.02091] | +0.00052 [-0.00658, +0.00762] | 121/135/0 | +0.00963 |
| [11,514](evidence/step-11514.json) | 16,384 | 3.68689 | +0.01444 [+0.00729, +0.02159] | +0.01318 [+0.00603, +0.02033] | +0.00025 [-0.00690, +0.00740] | 129/127/0 | +0.00954 |
| [11,650](evidence/step-11650.json) | 16,384 | 3.67457 | +0.01442 [+0.00739, +0.02145] | +0.01285 [+0.00582, +0.01988] | +0.00011 [-0.00692, +0.00714] | 125/131/0 | +0.00954 |

The [design](DESIGN.md) fixes step 11,778 on constructed histories as primary. The other stops are repeated exploratory observations. Scoring an observed continuation needs both context views. These scores measure no runtime savings. The [receipts](pins.json) bind the complete four-reader summaries.
