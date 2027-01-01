# Can stronger supervision teach the reader to compare two values?

[Protocol](DESIGN.md) · [Tables](TABLES.md) · [Aggregate](result.json) · [Path measurements](../edit_signal/TABLES.md)

All 12 students retrieved both requested pages for all 192 four-record
questions. All answered 96 correctly. None solved a complete layout or
a fixed archive across the four possible questions. All 192 updates in
each scaled fit used the temperature floor. P2 Product's cross entropy
on the 192 questions changed from 0.6932571 to 0.6932047 with scaling,
while the unit-temperature fit achieved 0.6931758. The accuracy and
complete-layout controls give no support for promoting this loss.

## Reproduction

Use Python 3.11, PyTorch on one CPU thread, no visible GPU and ordinary
FP32 defaults. For each of P1 and P2 use the original
[plain](../equality_probe/README.md) and
[Product](../page_comparison/README.md) CE captures. Then run the four
additional fits per arm in private storage. These scripts use the
registered generated cases only.

```bash
python -B -m edit_contrast.run --arm P2 --reader product --variant scaled > "$RUN"
python -BS -m edit_contrast.summary --inputs "${files[@]}" --sha256 "${pins[@]}" > "$OUT"
python -BS -m edit_contrast.table --aggregate result.json \
    --sha256 1adfe3f97e097c83744fb09db6bc37cd0550cca75eea94e8eb43f9a5a4b932f2 | cmp - TABLES.md
```

Use lowercase `plain` and `product` with variants `unit` and `scaled`.
Pass the exact file and independent digest arrays in matching order.
For P1 and then P2 pass plain CE, Product CE, plain Unit, plain Scaled,
Product Unit and Product Scaled. Retain only aggregate statistics and
digests for publication. Private predictions remain necessary to audit
individual answers. One seed and shared generated backgrounds limit
the interpretation to this design.
