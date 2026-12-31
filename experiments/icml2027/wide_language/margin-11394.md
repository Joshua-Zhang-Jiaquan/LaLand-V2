### F2 versus F1 during 131K training

Exploratory results from one seed and 256 shared development documents. Only 4K and 16K windows were scored. Positive values favor F2.

The 16K band is above zero at 6 of 6 steps. The extra gain band includes zero at 6 of 6. The 16K estimate reaches 0.5% at 2 of 6 steps. Its simultaneous lower bound exceeds 0.5% at 0 of 6.

| Step | Relative 16K loss reduction (%) | Extra 4K to 16K gain (nats per target) |
|---:|---:|---:|
| 11,002 | **+0.5149**<br>[+0.3361, +0.6974]<br>[+0.3004, +0.7295] | **+0.000650**<br>[−0.001405, +0.002587]<br>[−0.001803, +0.003104] |
| 11,008 | **+0.5333**<br>[+0.3527, +0.7122]<br>[+0.3183, +0.7482] | **+0.000827**<br>[−0.001175, +0.002701]<br>[−0.001544, +0.003198] |
| 11,136 | **+0.3780**<br>[+0.1933, +0.5636]<br>[+0.1564, +0.5996] | **+0.001190**<br>[−0.000674, +0.003049]<br>[−0.001095, +0.003475] |
| 11,264 | **+0.4632**<br>[+0.2785, +0.6436]<br>[+0.2459, +0.6805] | **+0.000629**<br>[−0.001297, +0.002473]<br>[−0.001678, +0.002936] |
| 11,392 | **+0.3852**<br>[+0.1931, +0.5702]<br>[+0.1622, +0.6082] | **+0.000487**<br>[−0.001695, +0.002433]<br>[−0.002058, +0.003032] |
| 11,394 | **+0.3845**<br>[+0.1942, +0.5664]<br>[+0.1633, +0.6057] | **+0.000410**<br>[−0.001775, +0.002375]<br>[−0.002123, +0.002942] |

Each cell gives the estimate, pointwise 95% interval and simultaneous 95% band in order. The relative reduction uses one minus the ratio of F2 to F1 mean loss. Extra gain subtracts F1’s 4K to 16K loss reduction from F2’s. Resampling documents within each domain 10,000 times gives a separate approximate band for each six-step family.
