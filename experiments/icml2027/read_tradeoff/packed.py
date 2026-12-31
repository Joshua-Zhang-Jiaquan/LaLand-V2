"""Sealed paired records for the packed development transfer. CPU only."""

import argparse
import base64
import json
from pathlib import Path
import sys
import numpy as np
import torch

from donor_65.members import read, sha, LANGUAGES
from donor_65 import run as parent
from pointer_posterior.crop import run as crop, values
from read_paths import measure
from suffix_cache import material
from suffix_cache.engine import N, check
from suffix_transfer.run import SOURCE
from window_gain import digest, fractions, summary

from . import reweight, contrast, WIDTHS

HERE = Path(__file__).resolve().parent
DESIGN = "70bb9f2768313a1e0c2a7ffad8968f058bebd101e1ffc5579b30967693a39939"
RULE = "c4534f12b0f96fb134042756dffd7830936672a81efa852320bf92ab8a5784b1"


def attach(root, pilot, archive):
    check(
        sha(HERE / "DEVELOPMENT.md") == DESIGN
        and sha(HERE / "__init__.py") == RULE
        and all(sha(HERE.parent / "suffix_cache" / f) == v for f, v in SOURCE.items()),
        "changed analysis",
    )
    donor = archive / "donor-F2-8954"
    long = archive / "prob-2ptr-65-F2-8954-v2"
    short = archive / "prob-crop-F2-8954-v1"
    expected = read(crop.HERE / "f2-8954.json", material.SHORT)
    binding, path, cuts, schedule, full, four = crop.material(root, pilot, donor, long)
    stored, chain = parent.snapshot(short, expected["receipt"], True)
    check(
        len(stored) == 21
        and stored[0] == binding == expected["binding"]
        and chain.hexdigest() == expected["receipt"],
        "short receipt changed",
    )
    mid = np.concatenate(
        [crop.verify(i, row, schedule) for i, row in enumerate(stored[1:])]
    )
    check(
        all(expected[k] == v for k, v in crop.report(mid, full, four).items()),
        "score integrity",
    )
    docs, source, pin, _, _ = crop.cue.packet(
        root,
        pilot,
        donor,
        HERE.parent / "donor_65/evidence/f2-8954.json",
        crop.prior.PRIOR,
    )
    ids = np.stack(docs)
    check(
        path == source
        and pin == binding["model"]
        and ids.shape == (40, 65536)
        and np.array_equal(ids[:, -16384:], np.stack([x.numpy() for x in cuts]))
        and expected["seed"] == 42
        and expected["split"] == "development"
        and binding["arm"] == "F2"
        and binding["step"] == 8954
        and LANGUAGES == ("english", "chinese"),
        "wrong population",
    )
    prior = np.stack([x[:, 4:6].reshape(40, 2, N) for x in (mid, full)], axis=1)
    check(
        all(
            np.array_equal(values(m)["native"].reshape(40, N), prior[:, i, 0])
            for i, m in enumerate((mid, full))
        ),
        "native view",
    )
    h = dict(
        protocol=DESIGN,
        rule=RULE,
        scorer=sha(Path(__file__)),
        query=sha(Path(measure.__file__)),
        index=SOURCE,
        short=material.SHORT,
        long=crop.PIN,
        inputs=digest(binding),
        split="development",
        step=8954,
        arm="F2",
        seed=42,
        model=pin,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    return h, ids, path, prior


@torch.inference_mode()
def score(net, doc):
    loss = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for w in WIDTHS:
            x = torch.from_numpy(doc[-w:].astype(np.int64))[None]
            prefix = net.commit(x[:, :-N])
            y = x[:, -N:].view(1, 8, 32)
            full = measure.view(net, x, prefix)
            first = measure.view(measure.First(net, "rounds"), x, prefix)
            measure.check_equal(first, measure.view(net, x, prefix, 0))
            check(torch.equal(full.pages, first.pages), "changed addresses")
            runs = []
            for v in (first, full):
                pair, _, old = measure.evaluate(
                    net, (v, v), y, audit=False, native=True
                )
                check(torch.equal(pair[0], pair[1]), "pointer arithmetic")
                runs.append(torch.stack((pair[0][0], old[0].double())).numpy())
            loss.append(np.stack(runs))
    return np.stack(loss)


def pack(i, row):
    check(row.shape == (2, 2, 2, 2, N) and row.dtype == np.float64, "wrong pair shape")
    return dict(
        index=i, data=base64.b64encode(row.astype("<f8").tobytes()).decode("ascii")
    )


def unpack(i, record, prior):
    check(
        set(record) == {"index", "data"}
        and type(record["index"]) is int
        and record["index"] == i
        and 0 <= i < 20,
        "wrong order",
    )
    x = np.frombuffer(
        base64.b64decode(record["data"], validate=True), dtype="<f8"
    ).reshape(2, 2, 2, 2, N)
    ref = prior[2 * i : 2 * i + 2]
    check(
        np.isfinite(x).all()
        and x.min() >= -1e-10
        and np.array_equal(x[:, :, 1, 1], ref[:, :, 1])
        and np.allclose(x[:, :, 1, 0], ref[:, :, 0], atol=1e-10, rtol=0),
        "native score drift",
    )
    return x


def stats(data):
    check(
        data
        and all(x.shape == (40, N) and np.isfinite(x).all() for x in data.values()),
        "panel",
    )
    rng = np.random.default_rng(42)
    weights = [fractions(10, rng) for _ in LANGUAGES]
    grid = np.stack(list(data.values()), axis=-1).reshape(2, 10, 2, 8, 32, -1)
    result = {}
    for mode, sl in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        x = grid[:, :, :, :, sl, :].mean((2, 3, 4))
        boot = sum(w @ r for w, r in zip(weights, x, strict=True)) / 2
        result[mode] = {
            k: summary(x[:, :, j], boot[:, j], LANGUAGES) for j, k in enumerate(data)
        }
    return result


def run(root, pilot, archive, private, receipt=None, replay=False):
    h, ids, path, prior = attach(root, pilot, archive)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        check(
            private.resolve() == private and private.stat().st_mode & 0o077 == 0,
            "private absolute directory required",
        )
        f = private / parent.FILES[0]
        if not f.exists():
            check(not any(private.iterdir()) and receipt is None, "unexpected archive")
            parent.custody.emit(f, h)
    rows, chain = parent.snapshot(private, receipt, replay)
    check(rows[0] == h, "wrong archive")
    scores = [unpack(i, row, prior) for i, row in enumerate(rows[1:])]
    if len(scores) < 20:
        check(
            not replay and torch.get_num_threads() == 1,
            "incomplete replay or wrong threads",
        )
        net, model = parent.load(path, h["model"], 65536)
        check(
            model["cycle"] == 4
            and model["step"] == 8954
            and model["arm"] == "F2"
            and model["seed"] == 42,
            "wrong model",
        )
        for i in range(len(scores), 20):
            pkt = pack(i, np.stack([score(net, doc) for doc in ids[2 * i : 2 * i + 2]]))
            data = unpack(i, pkt, prior)
            dest = private / parent.FILES[1 + i]
            parent.custody.emit(dest, pkt)
            check(parent.custody.consume(chain, dest) == pkt, "roundtrip")
            scores.append(data)
            print(
                i + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )
        del net
    x = np.concatenate(scores)
    # Only the two endpoint subsets were measured. Leave every other slice invalid.
    grid = np.full((40, 2, 8, 2, N), np.nan)
    grid[:, :, 0, 0] = x[:, :, 0, 0]
    grid[:, :, 7, 0] = x[:, :, 1, 0]
    data, audit = reweight(ids, grid)
    audit.update(
        native_terms=40 * 2 * N,
        native_max_abs=float(np.abs(x[:, :, 1, 0] - prior[:, :, 0]).max()),
        legacy_exact=True,
    )
    return dict(
        binding=h,
        receipt=chain.hexdigest(),
        pairs=20,
        targets=40 * N,
        draws=10000,
        primary="regret",
        audit=audit,
        results=dict(loss=stats(data), effect=stats(contrast(data))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "archive", "private"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
