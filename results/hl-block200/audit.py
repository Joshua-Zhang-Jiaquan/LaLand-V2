import os, sys
from data import *
from evaluate import panel, probe, language_indices
from pathlib import Path

W = Path(sys.argv[1]).resolve()
r = {}
docs = Bundle(W / "long-dev")
indices = language_indices(docs.rows)
dev = panel(W)
for n, _, _ in STAGES:
    gaps = []
    for d in range(2):
        for j in range(20):
            doc = docs.x[indices[d][j]] if n > 16384 else dev[d, j]
            x, y, pos = probe(doc, n, j, 4200 + d * 100 + j)
            assert np.array_equal(x[0, pos + 8 : pos + 12], y[0]) and np.array_equal(
                x[0, -8:], x[0, pos : pos + 8]
            )
            assert np.array_equal(x[1, pos : pos + 12], doc[pos : pos + 12]) and np.array_equal(
                x[2, -120:-116], y[2]
            )
            gaps.append(n - 40 - (pos + 12))
    assert n != 524288 or min(gaps) > 262144
    r[n] = [min(gaps), max(gaps)]
print("development inputs only", r)
record = []
for start, n, b, k in bundles():
    dest = bundle_path(W, start)
    if not dest.exists():
        break
    dataset = Bundle(dest)
    assert dataset.x.shape == (k * b, n)
    labels = 0
    for j in range(k):
        counts = [dataset.get(i)[1].sum().item() for i in range(b * j, b * (j + 1))]
        assert sum(x > 0 for x in counts) == b // 4
        labels += sum(counts)
    record.append(
        dict(start=start, release=sha(dest / "release.json"), labels=labels, positions=b * k * n)
    )
    print(record[-1])
save(
    Path(sys.argv[2]),
    dict(
        development_gap_ranges=r,
        source=sha(W / "src/files.sha256"),
        screen=read(W / "screen/release.json"),
        long_development=read(W / "long-dev/release.json"),
        verified=record,
    ),
)
