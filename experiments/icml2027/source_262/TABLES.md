# What changes beyond 262,144 tokens?

Each entry lists **source A / source B / equal mean** in nats per target. The two sources are from different domains. Each contributes 1,024 targets in four windows with overlapping prefixes. Treat these as training examples. No population interval or model selection follows from two sources.

A positive length effect favors 266,240 tokens over the last 262,144. A positive exchange effect favors the intact opening over 3,840 tokens from the other source. For the two gain rows, full loss is comparator minus F2, while each effect is F2 minus comparator. The last column requires both effects to be strictly positive on both sources, before rounding.

Step 11,394 is the earlier reading. The primary reading at step 11,650 uses F2 with its pointer on. First only disables the residual query in F2. F1 is a separately trained control.

## Pointer on

| Reader | Training step | Full loss or gain | Length effect | Exchange effect | Both on both |
|---|---:|---:|---:|---:|---|
| F2 | [11,394](evidence/step-11394.json) | 3.5303336 / 4.3525405 / 3.9414371 | -0.002510079 / -0.002138705 / -0.002324392 | -0.000165838 / -0.000125397 / -0.000145618 | No |
| F2 | [11,650](evidence/step-11650.json) | 3.5391465 / 4.3251672 / 3.9321569 | -0.002532709 / -0.001097164 / -0.001814937 | -0.001812692 / +0.000761014 / -0.000525839 | No |
| F2 first only | [11,394](evidence/step-11394.json) | 3.5291052 / 4.3519313 / 3.9405183 | -0.002065401 / -0.001602038 / -0.001833719 | +0.000758759 / -0.000182566 / +0.000288096 | No |
| F2 first only | [11,650](evidence/step-11650.json) | 3.5390600 / 4.3266641 / 3.9328621 | -0.002622082 / -0.002936401 / -0.002779241 | -0.001680136 / -0.000841481 / -0.001260809 | No |
| F1 | [11,394](evidence/step-11394.json) | 3.4849248 / 4.3649908 / 3.9249578 | -0.001234808 / -0.002371209 / -0.001803008 | -0.001415535 / -0.001712035 / -0.001563785 | No |
| F1 | [11,650](evidence/step-11650.json) | 3.4783935 / 4.3269582 / 3.9026758 | -0.000136203 / -0.002233838 / -0.001185020 | -0.000453607 / +0.001000349 / +0.000273371 | No |
| F2 gain vs first only | [11,394](evidence/step-11394.json) | -0.001228365 / -0.000609195 / -0.000918780 | -0.000444678 / -0.000536668 / -0.000490673 | -0.000924597 / +0.000057168 / -0.000433714 | No |
| F2 gain vs first only | [11,650](evidence/step-11650.json) | -0.000086514 / +0.001496854 / +0.000705170 | +0.000089373 / +0.001839236 / +0.000964305 | -0.000132556 / +0.001602495 / +0.000734970 | No |
| F2 gain vs F1 | [11,394](evidence/step-11394.json) | -0.045408783 / +0.012450293 / -0.016479245 | -0.001275271 / +0.000232504 / -0.000521384 | +0.001249697 / +0.001586638 / +0.001418167 | No |
| F2 gain vs F1 | [11,650](evidence/step-11650.json) | -0.060753035 / +0.001790934 / -0.029481051 | -0.002396507 / +0.001136674 / -0.000629916 | -0.001359085 / -0.000239335 / -0.000799210 | No |

## Pointer off

| Reader | Training step | Full loss or gain | Length effect | Exchange effect | Both on both |
|---|---:|---:|---:|---:|---|
| F2 | [11,394](evidence/step-11394.json) | 3.6519649 / 4.4346423 / 4.0433036 | -0.000398508 / -0.002521832 / -0.001460170 | +0.001765307 / +0.000033108 / +0.000899207 | No |
| F2 | [11,650](evidence/step-11650.json) | 3.6595362 / 4.4041274 / 4.0318318 | -0.001003723 / -0.001752852 / -0.001378288 | +0.000061113 / +0.000281828 / +0.000171470 | No |
| F2 first only | [11,394](evidence/step-11394.json) | 3.6506381 / 4.4338983 / 4.0422682 | -0.000147371 / -0.001876447 / -0.001011909 | +0.002828334 / -0.000296682 / +0.001265826 | No |
| F2 first only | [11,650](evidence/step-11650.json) | 3.6595331 / 4.4055153 / 4.0325242 | -0.001244742 / -0.003421878 / -0.002333310 | -0.000286427 / -0.001055136 / -0.000670781 | No |
| F1 | [11,394](evidence/step-11394.json) | 3.6037561 / 4.4507485 / 4.0272523 | +0.002385290 / -0.002216687 / +0.000084301 | +0.001603365 / -0.001792590 / -0.000094612 | No |
| F1 | [11,650](evidence/step-11650.json) | 3.5967783 / 4.4029134 / 3.9998459 | +0.002755131 / -0.001666855 / +0.000544138 | +0.002373242 / +0.000796597 / +0.001584920 | No |
| F2 gain vs first only | [11,394](evidence/step-11394.json) | -0.001326819 / -0.000744048 / -0.001035434 | -0.000251138 / -0.000645384 / -0.000448261 | -0.001063027 / +0.000329790 / -0.000366619 | No |
| F2 gain vs first only | [11,650](evidence/step-11650.json) | -0.000003083 / +0.001387871 / +0.000692394 | +0.000241019 / +0.001669026 / +0.000955022 | +0.000347540 / +0.001336963 / +0.000842252 | Yes |
| F2 gain vs F1 | [11,394](evidence/step-11394.json) | -0.048208846 / +0.016106182 / -0.016051332 | -0.002783798 / -0.000305144 / -0.001544471 | +0.000161942 / +0.001825697 / +0.000993819 | No |
| F2 gain vs F1 | [11,650](evidence/step-11650.json) | -0.062757863 / -0.001214060 / -0.031985961 | -0.003758854 / -0.000085996 / -0.001922425 | -0.002312129 / -0.000514770 / -0.001413449 | No |

These estimates use frozen CPU BF16 scoring. Rebuild with `python -BS -m source_262.table` from `experiments/icml2027`. See the [protocol](DESIGN.md) and [measurements](README.md).
