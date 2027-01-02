"""Read-only ordinary F2 analysis. No model inference or private artifact writes."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from . import check, frozen, pin, wire
from . import score, stats
from .identity import header


def collect(root, pilot, endpoint, private, receipt, shared, primary, base):
    """Require both complete archives before any document enters the comparison."""
    h = frozen()
    check(pin(receipt), "wrong external receipt")
    from ordinary_terms.capture import replay
    from endpoint_correction import capture as control

    docs, keys, losses, common = replay(
        root, pilot, endpoint, private, receipt, shared=shared,
        primary=primary, base=base, include_shared=True)
    other, chain = control.prefix(endpoint, h["header"], h["receipt"], True)
    check(chain.hexdigest() == h["receipt"] and len(other) == 256, "unaligned endpoint")
    ids = score.roster(keys, common)
    native = losses["native"]
    check(native.dtype == np.float64 and native.shape == (256,256)
          and docs.dtype == np.dtype("<u4") and docs.shape == (256,16384)
          and not native.flags.writeable and not docs.flags.writeable, "mutable inputs")
    # The companion capture has verified the token-wise FP32 reductions exactly.
    # Also compare their population means in FP64 with the private scores.
    short = np.array([row["scores"]["short"]["live"] for row in other])
    deviation = float(np.abs(short-native.mean(axis=1)).max())
    check(deviation < 1e-5, "inconsistent native score")
    longer = np.array([other[i]["scores"]["long"]["live"] for i in ids])
    panel, errors, counts = [], [], []
    for k, i in enumerate(ids):
        partner = ids[k ^ 1]
        check(keys[partner][0] == keys[i][0] and partner != i, "invalid paired opening")
        terms, drift, coverage = score.one(docs[i], docs[partner], native[i])
        panel.append(terms)
        errors.append(drift)
        counts.append(coverage)
        if not (k+1)%60:
            print(k+1, "rows verified", file=sys.stderr, flush=True)
    result = stats.analyze(np.stack(panel), longer, np.stack(errors), stats.term_counts(counts))
    from .table import validate
    return validate(dict(header(receipt), deviation=deviation, **result))


def main():
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    for k in ("root","pilot","endpoint","private","shared","primary","base"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--receipt",required=True)
    sys.stdout.buffer.write(wire(collect(**vars(p.parse_args()))))


if __name__ == "__main__":
    main()
