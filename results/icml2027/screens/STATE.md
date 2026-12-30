# Two tied state updates over one lexical read

The first local loop improved 16K text prediction at 268,435,456 training positions. The exact-answer ranking changed with the training budget. **These measurements do not yet show that the loop uses a longer prefix more effectively.**

![Causal loss through 512 updates and exact answers at two checkpoints](../../../paper/icml2027/results/state.svg)

## What changed

Both runs use the same example order, seed 42, H/L hierarchy, lexical index, copy head design, mask schedule and token decoder. S21 adds a 160-wide local state initialized from the block plan and the mean of the valid retrieved values. Two tied updates mix the 32 hidden slots, then adjust the plan before denoising. The reader selects the pages once. The loop adds 507,520 trainable parameters. It changes random draws for some later weights, including the pointer. This comparison measures complete systems. See the [numerical checks](../../../experiments/icml2027/mechanism_audit/README.md) for the scope of the initialization and gradient audits.

## Matched training exposure

| Updates | Positions | S17 NLL | S21 NLL | S21 − S17, paired 95% interval |
|---:|---:|---:|---:|---:|
| 128 | 67,108,864 | 7.4902 | 7.1900 | −0.3002 [−0.3268, −0.2708] |
| 256 | 134,217,728 | 7.2471 | 7.1673 | −0.0799 [−0.0911, −0.0687] |
| 384 | 201,326,592 | 7.1592 | 7.1024 | −0.0568 [−0.0665, −0.0472] |
| 512 | 268,435,456 | 7.0744 | 7.0249 | −0.0495 [−0.0587, −0.0400] |

At step 512 S21 reduced 16K causal NLL by 0.70%. It reduced 4K NLL from 7.0627 to 7.0155. The improvement in the short-minus-long contrast was 0.0023 [−0.0013, 0.0061] nats per token. The two systems still incurred small losses from a longer prefix. All four 16K domain losses favored S21 at this step. The largest reduction was in QA.

| Endpoint | S17 single pass | S21 local state |
|---|---:|---:|
| Questions with all required pages | 359/512 | 359/512 |
| Causal NLL on linked answers | 3.0222 | 2.9575 |
| Span | 122/128 | 123/128 |
| Latest value | 113/128 | 119/128 |
| Arithmetic | 0/128 | 0/128 |
| Related keys | 0/128 | 0/128 |
| Complete answers | 235/512 | 242/512 |
| Regions hit, English / Chinese | 20 / 20 | 20 / 20 |
| Net single-key recoveries, English / Chinese | 1 / 3 | 2 / 4 |
| Training throughput, positions/s | 421,739 | 410,460 |
| Measured board memory, GiB/card | 72.35 | 72.14 |
| Sampled GPU activity | 99.36% | 98.37% |

The exact-answer difference was +1.37 percentage points [0.59, 2.15]. The separate single-key net difference was +5 points [0.0, 12.5]. S21 clears the early counts with 2/20 in English and 4/20 in Chinese. It does not clear the stronger long-range confirmation requirements. This comparison pools no tasks from the sealed panels.

## First clock crossing

The training clock triggers a checkpoint before the scheduled evaluation when accrued time first crosses one H100-hour. The recorded time below includes that evaluation. Each run used eight H100s.

| Metric | S17 | S21 |
|---|---:|---:|
| Updates | 273 | 264 |
| Recorded trainer H100-hours | 1.0711 | 1.0741 |
| Causal text NLL | 7.2427 | 7.1943 |
| Complete page sets | 359/512 | 359/512 |
| Span answers | 114/128 | 67/128 |
| Update answers | 85/128 | 72/128 |
| Complete answers | 199/512 | 139/512 |

The −11.72 point difference [−15.43, −7.81] reverses the endpoint ranking. A single threshold and one seed cannot establish cost efficiency. We retain the prospective finalist clock, matched length requirements and independent confirmation.

## Verification

The [trajectory](trajectory-21-17.json) pins the [S17](s17-lexical-s42.json) and [S21](s21-local-s42.json) reports. The [replay](../../../experiments/icml2027/analysis_dev/README.md) checks the clock payload hashes and reconstructs language and answer panels. Intervals use 10,000 paired document draws, stratified separately for each panel. They measure document uncertainty conditional on a single seed. Telemetry covers 100 synchronized updates after 20 warmups. Activity is a time fraction. It does not measure floating-point efficiency.

## What changes with a persistent carry?

[S22](s22-persistent-s42.json) adds 102,560 parameters to S21 and uses the preceding state from an affine scan over committed clean blocks. Both models use two tied updates at each read. The [paired trajectory](trajectory-22-21.json) preserves the same examples and seed. It compares the complete systems, including downstream differences in initialization. The persistent version must construct its carry during prefill. Prefill costs require separate measurement even if training speeds are close.

| Updates | Local S21 NLL | Persistent S22 NLL | Difference, paired 95% interval |
|---:|---:|---:|---:|
| 128 | 7.1900 | 7.2853 | +0.0953 [0.0754, 0.1162] |
| 256 | 7.1673 | 7.1913 | +0.0240 [0.0167, 0.0314] |
| 384 | 7.1024 | 7.1034 | +0.0010 [−0.0062, 0.0079] |
| 512 | 7.0249 | 7.0363 | +0.0114 [0.0039, 0.0188] |

S22 had higher causal loss on all four domains at the endpoint and also had higher 4K loss by 0.0103 [0.0026, 0.0175] nats. The change in the short-minus-long benefit was −0.0011 [−0.0045, 0.0024] nats. Both variants still gave higher loss at 16K than 4K.

| Endpoint | Local S21 | Persistent S22 |
|---|---:|---:|
| All required page sets | 359/512 | 359/512 |
| Complete answers | 242/512 | 245/512 |
| Direct spans | 123/128 | 124/128 |
| Latest value | 119/128 | 121/128 |
| Related records | 0/128 | 0/128 |
| Arithmetic | 0/128 | 0/128 |
| Single-key net, English / Chinese | 2 / 4 | 4 / 5 |
| Training positions/s | 410,460 | 411,112 |
| Sampled board usage | 90.57% | 90.53% |
| Sampled activity | 98.37% | 98.27% |

The exact recovery difference is +0.59 percentage points [0.00, 1.37]. The single-key difference is +7.5 points [−2.5, 17.5]. Both intervals include zero.

S22 reached the first trainer-hour alarm at step 259 with 1.0745 recorded hours. It recovered 143/512 versus S21's 139/512 at step 264 and 1.0741 hours. NLL favored S22 by 0.0168 nats [0.0064, 0.0273] at that alarm, driven by the Chinese slice. Both times include evaluation and exceed the one-hour threshold by more than 2%. The alarm and the equal-position endpoint are separate comparisons. The later finalist rule uses a prospective clock target.

## Local state with latent denoising

[S23](s23-latent-s42.json) tested a two-round continuous latent update with a fixed training teacher. Both S23 and S21 use the same token diffusion decoder and lexical search. The [trajectory](trajectory-23-21.json) compares complete training recipes. The S23 change includes the auxiliary objective, sampled state and teacher. It cannot isolate a single source of the difference.

| Updates | S21 deterministic | S23 latent | S23 − S21 causal NLL, paired 95% interval |
|---:|---:|---:|---:|
| 128 | 7.1900 | 7.2883 | +0.0983 [0.0836, 0.1114] |
| 256 | 7.1673 | 7.1891 | +0.0218 [0.0138, 0.0316] |
| 384 | 7.1024 | 7.1247 | +0.0224 [0.0145, 0.0300] |
| 512 | 7.0249 | 7.0571 | +0.0322 [0.0230, 0.0409] |

S23 lost on all four 16K domains and at 4K. The change in short-minus-long benefit was +0.0029 [−0.0006, 0.0062] nats. Both models retrieved 359/512 complete sets. S23 generated 238/512 exact answers, comprising 122 spans and 116 updates. S21 generated 242/512. The difference was −0.78 percentage points [−1.76, 0.20]. Both recovered zero arithmetic and zero related answers. S23 recovered 1/20 English and 2/20 Chinese single keys net of removals. The English count falls below the stage threshold.

The S23 profile recorded 348,682 positions/s versus 410,460 for S21. The first trainer-hour alarm at step 234 gave 7.2321 NLL and 59 exact answers for S23. Its recorded trainer cost was 1.0759 H100-hours before adding 0.4774 for teacher preparation. At the 512 endpoint these costs sum to 2.6952 H100-hours. The ledger bills the shared teacher once. Any scientific comparison prices its preparation in each dependent recipe. These observations do not match elapsed cost.

## What does the second tied update contribute?

[S31](s31-one-s42.json) and [S21](s21-local-s42.json) use 200,198,305 parameters each. Their training configs differ only in run ID and the number of passes through the same cell. They use the same training seed, initialization policy and data order. This [paired comparison](trajectory-31-21.json) separates update count more directly than adding the entire cell to S17. Both models use one lexical lookup per block and four token-reveal passes.

| Updates | S31 one pass | S21 two passes | S31 − S21 causal NLL, paired 95% interval |
|---:|---:|---:|---:|
| 128 | 7.2924 | 7.1900 | +0.1025 [0.0798, 0.1271] |
| 256 | 7.2386 | 7.1673 | +0.0713 [0.0616, 0.0813] |
| 384 | 7.1308 | 7.1024 | +0.0284 [0.0208, 0.0362] |
| 512 | 7.0639 | 7.0249 | +0.0389 [0.0293, 0.0481] |

The second update lowered 16K NLL by 0.55% at the endpoint. The difference favored two updates in every domain. At 4K the reduction was 0.0354 [0.0252, 0.0446] nats. Subtracting the two context gains gives +0.0035 [−0.0005, 0.0078] nats in favor of the second update. This leaves the specific value of a longer prefix unresolved.

| Outcome | One pass | Two passes |
|---|---:|---:|
| First alarm, step | 271 | 264 |
| First alarm, recorded H100-hours | 1.0724 | 1.0741 |
| First alarm, linked exact | 110/512 | 139/512 |
| Endpoint, complete evidence | 359/512 | 359/512 |
| Endpoint, linked exact | 243/512 | 242/512 |
| Endpoint, direct spans | 122/128 | 123/128 |
| Endpoint, latest values | 121/128 | 119/128 |
| Endpoint, net single keys in English / Chinese | 3 / 4 | 2 / 4 |
| Training positions/s | 417,800 | 410,460 |

With two passes, complete answer accuracy at the early clock was 5.66 points higher [0.59, 10.74]. At 512 updates it was 0.20 points lower [−0.98, 0.39]. Neither model recovered any related or arithmetic answers. Two passes cost 1.76% of training throughput. The first alarm overshot by more than 2% in both cases. The numerical NLL improvement meets the magnitude criterion at equal positions for this one seed. The registered test also needs net-exact gains, matched costs, independent seeds and long-distance evidence.

## Do latent updates help a persistent state?

[S24](s24-latent-persistent-s42.json) completes the local versus persistent and deterministic versus latent screen. All four models used the same 268,435,456 positions. Short and full losses use the same natural suffixes. Exact answers come from a separate constructed development panel.

| Configuration | 4K NLL | 16K NLL | Linked exact | Single-key net EN / ZH | Positions/s |
|---|---:|---:|---:|---:|---:|
| S21 local deterministic | 7.0155 | 7.0249 | 242/512 | 2 / 4 | 410,460 |
| S22 persistent deterministic | 7.0258 | 7.0363 | 245/512 | 4 / 5 | 411,112 |
| S23 local latent | 7.0506 | 7.0571 | 238/512 | 1 / 2 | 348,682 |
| S24 persistent latent | 7.0315 | 7.0380 | 229/512 | 1 / 5 | 348,930 |

Compared with [S22](trajectory-24-22.json), S24 increased 16K NLL by 0.0017 [−0.0054, 0.0086] and reduced exact recovery by 3.13 points [1.76, 4.49]. The short-minus-long contrast improved by 0.0040 [0.0013, 0.0065] nats. Both absolute losses still increased with more context and the shift came largely from a worse 4K score. Compared with [S23](trajectory-24-23.json), S24 reduced 16K NLL by 0.0191 [0.0112, 0.0271] but lost 1.76 points [0.59, 2.73] on exact recovery. S24 retrieved 359 complete sets and generated 121 direct spans, 108 latest values, zero related and zero arithmetic answers. Its English count falls short of the stage threshold.

The [price records](state-clocks.json) distinguish post-update from exit costs. Both latent recipes include the [teacher preparation](teacher-clock.json) of 0.4774 H100-hours. At step 512, S23 and S24 cost 2.6952 and 2.7068 through the final update. Including the final save and trainer exit gives 2.7117 and 2.7227. The [CPU initialization reconstruction](../../../experiments/icml2027/initial_weights/README.md) found differences in 13 shared tensors for S24 relative to each counterfactual. These are exploratory comparisons of the full recipes.

## How deep should the local state update be?

Training four tied updates in [S32 instead of two in S21](trajectory-32-21.json) increased 16K causal NLL by 0.02291 [0.01493, 0.03046]. All four domains worsened. Linked exact changed from 242 to 240 of 512. Single-key net fell from six to four of 40. The two models had comparable qualification rates of 410,460 and 410,106 positions/s.

A separate [eight-update extrapolation](extrapolate-r8.json) kept S21's trained weights frozen. The 16K NLL improvement was 0.0000205 [−0.0000185, +0.0000608] across 256 documents. Net exact stayed at six of 40 and intact answer NLL increased by 0.00160 [0.00094, 0.00230]. The [observer](../../../experiments/icml2027/context_dev/README.md) passed its mutation check and charged 0.165 H100-hours inside a 0.196 H100-hour scheduler allocation. This was an inference change only. The two-update local cell remains the reference at this stage.

## Does aligning the sampling seed help the persistent latent model?

We replayed [S24](s24-latent-persistent-s42.json) on eight H100s using the [two prefill conditions](../../../experiments/icml2027/seed_dev/README.md). The historical condition encoded the prefix using seed 42. The aligned condition used each query's prediction seed for its prefix too. Both conditions used the same prediction seeds. The original results reproduced exactly. All 672 paired routes agreed. The latent state changed on all 512 linked queries, with maximum absolute difference 0.09873.

| Development measure | Historical | Aligned | Aligned minus historical [95% interval] |
|---|---:|---:|---:|
| Linked exact | 229/512 | 229/512 | 0 [0, 0] |
| Intact single-key exact | 6/40 | 6/40 | 0 [0, 0] |
| Linked causal loss per answer token | 2.996884 | 2.996902 | +0.000018 [−0.000178, +0.000197] |
| Linked first-token loss | 2.718384 | 2.718815 | +0.000431 [+0.000086, +0.000740] |
| Single-key first-token loss | 4.056410 | 4.056404 | −0.000006 [−0.000862, +0.000854] |

The [aggregate](s24-seed.json) uses nats and pointwise intervals from 10,000 paired document resamples. First-token loss rose slightly on linked answers, with no gain in exact recovery. The results give no reason to change the screen ranking. They address a specific inference choice on one checkpoint. They do not measure variation across training seeds or general language loss.

The worker committed 13,636,608 clean positions during evaluation and used 0.1889 scheduler H100-hours. The [exporter](../../../experiments/icml2027/seed_results/README.md) reconstructed the same public file twice from one successful allocation.
