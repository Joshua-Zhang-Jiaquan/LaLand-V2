# F2 with 131,072 positions from one training record

Nats per target, with paired 95% intervals over 36 reciprocal pairs. Positive length values favor longer context. Positive exchange values favor the original prefix. First and later mean positions within each block of 32 targets. The original 65K crop selects the ordered pages for the fixed-address controls.

## Step 10,882 · Trained at 65,536

[Aggregate](evidence/step-10882.json) · [F2 profile](evidence/f2-10882.json) · [Training boundary](../boundary_snapshot/evidence/F2-10882.json)

Native loss was 3.565087 at 65K, 3.567436 at 131K and 3.569415 with the distant prefix exchanged. The joint native criterion failed. The zero control matched exactly.

| Loss difference | All positions | First | Later |
|---|---:|---:|---:|
| 65K minus 131K, native | -0.002348 [-0.007421, +0.003079] | -0.000724 [-0.019994, +0.018476] | -0.002401 [-0.007652, +0.003134] |
| Exchanged minus original, native | +0.001980 [-0.003288, +0.008098] | -0.010649 [-0.029094, +0.008018] | +0.002387 [-0.003065, +0.008688] |
| Same ordered pages, pointer enabled | +0.003360 [+0.001746, +0.005003] | -0.003402 [-0.012429, +0.005134] | +0.003578 [+0.001842, +0.005365] |
| 65K minus 131K, pointer disabled | -0.003303 [-0.004899, -0.001642] | +0.002294 [-0.008105, +0.012997] | -0.003484 [-0.005218, -0.001667] |
| Exchanged minus original, pointer disabled | +0.002440 [+0.000389, +0.004530] | -0.005478 [-0.017386, +0.005232] | +0.002695 [+0.000446, +0.005045] |
| Same ordered pages, pointer disabled | +0.003830 [+0.002157, +0.005549] | -0.002891 [-0.015152, +0.007790] | +0.004047 [+0.002188, +0.006032] |
| Same pages and pointer disabled, corrected for the zero control | +0.003830 [+0.002157, +0.005549] | -0.002891 [-0.015152, +0.007790] | +0.004047 [+0.002188, +0.006032] |
| Same pages, pointer and linear paths disabled | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| One minus two queries at 131K, native | -0.000069 [-0.000306, +0.000161] | -0.000389 [-0.001593, +0.000837] | -0.000059 [-0.000295, +0.000170] |
| Second query gain at 131K minus 65K | -0.000100 [-0.000436, +0.000225] | -0.000775 [-0.002602, +0.001066] | -0.000078 [-0.000418, +0.000252] |
| Second query gain on original minus exchanged | +0.000041 [-0.000312, +0.000390] | -0.000711 [-0.002582, +0.001105] | +0.000066 [-0.000298, +0.000416] |
| One minus two queries at 131K, pointer disabled | -0.000035 [-0.000276, +0.000200] | -0.000271 [-0.001642, +0.001123] | -0.000027 [-0.000264, +0.000202] |
