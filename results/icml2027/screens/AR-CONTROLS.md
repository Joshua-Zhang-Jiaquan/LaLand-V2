# Autoregressive models at equal exposure

[Paired analysis](../../../experiments/icml2027/control_panel/README.md) · [All results](../LATEST.md) · [Architecture factors](FACTORIAL.md)

**S30 and S34 had similar text loss. Their answer recovery differed sharply.** We compared two flat lexical readers with the dense causal model at seed 42. Each model trained for 512 updates and 268,435,456 positions. These comparisons were chosen after seeing S34. They hold the autoregressive decoder family fixed. Training costs and other architectural choices differ.

## Dense control

| Model | 16K NLL | 4K minus 16K | Exact linked | Net English / Chinese | Positions/s | Billed H100-hours |
|---|---:|---:|---:|---:|---:|---:|
| [S29 lexical](s29-flat-ar-s42.json) | 6.6824 | −0.0253 | 221/512 | 0 / 7 | 361,071 | 2.302 |
| [S30 lexical, two tied updates](s30-flat-ar-loop-s42.json) | 6.6271 | −0.0354 | 219/512 | 0 / 6 | 357,389 | 2.304 |
| [S34 dense](s34-dense-s42.json) | 6.6297 | −0.0466 | 0/512 | 0 / 0 | 424,391 | 1.773 |

Negative 4K minus 16K values mean the extra prefix raised loss on the same suffix. Both lexical readers had zero net English single-key recoveries in 20 trials. S30 had 15.8% lower synchronized throughput than dense S34 and consumed 0.531 more H100-hours.

| Paired difference | S29 minus S34 | S30 minus S34 |
|---|---:|---:|
| 16K text loss in nats/token | +0.0527 [−0.0484, +0.1455] | −0.0026 [−0.0987, +0.0852] |
| 4K minus 16K loss | +0.0213 [+0.0076, +0.0358] | +0.0112 [−0.0043, +0.0276] |
| Linked causal loss in nats/token | −3.5901 [−3.8629, −3.3065] | −3.6013 [−3.8606, −3.3263] |
| Linked exact in percentage points | +43.16 [+41.21, +45.12] | +42.77 [+40.62, +44.92] |
| Net single-key recovery in percentage points | +17.5 [+7.5, +27.5] | +15.0 [+5.0, +25.0] |

The [paired records](ar-control-34.json) use 10,000 stratified document draws and pointwise 95% intervals. Both 16K text intervals include zero. The S30 point estimate is a 0.039% reduction. This is below the planned 0.5% confirmation threshold, which requires matched cost and fresh seeds. S29 already achieves comparable retrieval without the tied updates. The comparison against S34 cannot attribute the retrieval gains to state iteration.

Two reconstructions agreed byte for byte. SHA-256 of the published record is `a3ce4e4d7e798a77a97d2fa7836caa922fe0c064bf2c4903a182fcfed81b2c0d`. Use the linked public verifier for the point estimates and identity checks. Reproducing draws requires private development records.
