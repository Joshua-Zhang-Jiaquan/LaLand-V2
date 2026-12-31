"""Matched 16K crops of the authenticated F2 reciprocal development panel."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65.members import require, sha, read, CROP, TARGET, SHORT
from donor_65 import run as parent
from cued_65 import check as cue
from distant_sums import custody
from window_gain import digest
from ..long import run as prior, score
from .. import network, scoring, probability
from . import report

HERE = Path(__file__).resolve().parent
W = 16384
PIN = "29da50be583b7d8ac2755b1ed0eaf23e61d865669a6d0433c393f2424cdca9de"


def resolve(x):
    """Enumerate every address from a visible prefix, with a crop-specific floor."""
    require(
        x.shape == (W,)
        and x.dtype == torch.long
        and x.device.type == "cpu"
        and ((x >= 0) & (x < 248070)).all(),
        "invalid short history",
    )
    pos = torch.arange((W - TARGET) // 16, W // 16, 2)
    info = {}
    native, final = cue.coverage.decide(x.int().view(1, -1, 16), pos, info)
    local = info["local_pair"]
    flags = torch.stack(
        [info[k][0] for k in ("redirected", "suffix_match", "long_match")], -1
    )
    require(
        native.shape == final.shape == local.shape == (1, 8, 2)
        and flags.shape == (8, 3),
        "wrong route shape",
    )
    for j, p in enumerate(pos.tolist()):
        a, b, c, bits, switch = cue.coverage._reference(x[: p * 16].numpy())
        require(
            all(
                tuple(t[0, j].tolist()) == ref
                for t, ref in zip((native, final, local), (a, b, c), strict=True)
            )
            and all(0 <= v < p - 1 for v in (*a, *b, *c))
            and flags[j].tolist() == [bool(switch), bool(bits & 1), bool(bits & 2)]
            and any(r < (W - SHORT) // 16 for r in a) == bool(flags[j].any()),
            "invalid chronological decision",
        )
    return flags.numpy(), native, final


def material(root, pilot, archive, original):
    public = read(HERE.parent / "long/f2-8954.json", PIN)
    header, docs, path, old, deployed, redirects, routes = prior.material(
        root, pilot, archive
    )
    rows, chain = parent.snapshot(original, public["receipt"], True)
    require(
        len(rows) == 21
        and rows[0] == header == public["binding"]
        and chain.hexdigest() == public["receipt"],
        "original binding",
    )
    data = np.concatenate(
        [
            prior.unpack(i, v, old, deployed, redirects, routes)
            for i, v in enumerate(rows[1:])
        ]
    )
    previous = prior.aggregate(data, redirects)
    require(all(public[k] == v for k, v in previous.items()), "original aggregate")
    cuts = []
    schedule = []
    for doc in docs:
        x = torch.from_numpy(doc[-W:].astype(np.int64)).clone()
        require(
            x.shape == (W,) and np.array_equal(x[-TARGET:].numpy(), doc[-TARGET:]),
            "suffix mismatch",
        )
        choice, native, primary = resolve(x)
        cuts.append(x)
        schedule.append(
            (
                score.routing(choice[:, 0].tolist(), native, primary),
                choice[:, 0],
                native,
            )
        )
    require(len(cuts) == 40, "wrong panel")
    binding = dict(
        version="paired-short-v1",
        parent=PIN,
        model=header["model"],
        ordered_routes=digest([a[0] for a in schedule]),
        inputs=digest([sha_from_tensor(x) for x in cuts]),
        precision="cpu-bf16",
        step=8954,
        arm="F2",
        seed=42,
        split="development",
        implementation=digest(
            [
                sha(Path(x))
                for x in (
                    HERE / "DESIGN.md",
                    __file__,
                    report.__code__.co_filename,
                    network.__file__,
                    prior.__file__,
                    score.__file__,
                    probability.__file__,
                    scoring.__file__,
                )
            ]
        ),
    )
    return binding, path, cuts, schedule, data[:, 0, :6], data[:, 0, 6]


def sha_from_tensor(x):
    from hashlib import sha256

    return sha256(x.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


@torch.inference_mode()
def measure(net, cued, x, native, audit):
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        ids = x[None]
        prefix = net.commit(ids[:, :-TARGET])
        raw, checks = score.measured(net, cued, ids, audit=audit)
        control = score.ordinary(net, ids, prefix)
        pages, likelihood, _ = parent.score.read(net, ids, prefix)
        require(
            torch.equal(pages, native)
            and np.array_equal(likelihood[0].double().numpy(), control[1].ravel()),
            "original native score mismatch",
        )
    checks["native_reference"] = True
    return np.concatenate((raw, control)), checks


def verify(q, record, schedule):
    require(
        set(record) == {"ordinal", "payload", "audits"}
        and type(record["ordinal"]) is int
        and record["ordinal"] == q
        and len(record["audits"]) == 2,
        "pair header",
    )
    x = np.frombuffer(
        base64.b64decode(record["payload"], validate=True), dtype="<f8"
    ).reshape(2, 6, 8, 32)
    require(np.isfinite(x).all() and x.min() >= -1e-10, "pair scores")
    for j, a in enumerate(record["audits"]):
        expected, mask, _ = schedule[2 * q + j]
        require(
            a["native_reference"] is True
            and a["routing"] == expected
            and a["changed"] == int(mask.sum())
            and a["denoise"] == 1
            and a["logits"] == 4
            and a["projected"] == 256
            and a["max_deployment_delta"] == float(np.abs(x[j, 0] - x[j, 2]).max()),
            "invalid route or scores",
        )
        require(np.array_equal(x[j, 0, ~mask], x[j, 1, ~mask]), "idle pointer changed")
        if q in (0, 10):
            require(
                a["mutations_checked"] == 1
                and a["verified_primary"] is True
                and a["dense_positions"] == 32
                and 0 <= a["nats_error"] < 2e-5
                and 0 <= a["norm_error"] < 1e-12
                and 0 <= a["probability_error"] < 1e-12,
                "invalid arithmetic proof",
            )
    return x


def run(root, pilot, archive, original, private, receipt=None, replay=False):
    header, path, cuts, schedule, long, crop = material(root, pilot, archive, original)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        f = private / parent.FILES[0]
        if not f.exists():
            require(
                receipt is None
                and not private.is_symlink()
                and not any(private.iterdir()),
                "new archive expected",
            )
            custody.emit(f, header)
    rows, chain = parent.snapshot(private, receipt, replay)
    require(rows[0] == header, "incorrect binding")
    small = [verify(i, item, schedule) for i, item in enumerate(rows[1:])]
    if len(small) < 20:
        require(not replay, "missing records")
        net, identity = parent.load(path, header["model"], CROP)
        require(
            identity["step"] == 8954
            and identity["cycle"] == 4
            and identity["arm"] == "F2"
            and identity["seed"] == 42,
            "wrong checkpoint",
        )
        cued = cue.reader.view(net)
        for q in range(len(small), 20):
            results = [
                measure(net, cued, cuts[i], schedule[i][2], q in (0, 10))
                for i in (2 * q, 2 * q + 1)
            ]
            item = prior.packet(
                q, np.stack([x[0] for x in results]), [x[1] for x in results]
            )
            result = verify(q, item, schedule)
            f = private / parent.FILES[q + 1]
            custody.emit(f, item)
            require(custody.consume(chain, f) == item, "changed receipt")
            small.append(result)
            rows.append(item)
            print(
                q + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )
    audits = [a for row in rows[1:] for a in row["audits"] if "dense_positions" in a]
    require(len(audits) == 4, "audit size")
    res = report(np.concatenate(small), long, crop)
    return dict(
        binding=header,
        receipt=chain.hexdigest(),
        max_dense_error=max(a["nats_error"] for a in audits),
        checked_dense_positions=128,
        native_reference=40,
        redirected16=sum(int(t[1].sum()) for t in schedule),
        **res,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "archive", "original", "private"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
