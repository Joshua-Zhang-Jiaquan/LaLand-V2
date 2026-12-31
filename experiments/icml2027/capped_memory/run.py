"""Receipt-locked analysis of 20 registered packed development pairs."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65 import run as parent
from donor_65.members import require, sha, read, CROP, REMOTE
from cued_gate import reader as cue
from distant_sums import custody
from pointer_posterior.long import run as prior
from pointer_posterior.crop import audit
from window_gain import digest
from . import check, state, reader, forward, stats

HERE = Path(__file__).resolve().parent
ORDER = (0, 10)


def dependencies():
    return digest(
        [
            sha(Path(f))
            for f in (
                HERE / "DESIGN.md",
                __file__,
                state.__file__,
                check.__file__,
                reader.__file__,
                forward.__file__,
                stats.__file__,
                prior.__file__,
                audit.__file__,
                cue.__file__,
                state.direct.__file__,
                forward.prepare.__code__.co_filename,
            )
        ]
    )


def material(root, pilot, archive, short, long):
    baseline, docs, path, old, deployed, mask, routes = prior.material(
        root, pilot, archive
    )
    folder = HERE.parent / "pointer_posterior"
    before, s = audit.read(folder / "crop/f2-8954.json", audit.A, short)
    after, t = audit.read(folder / "long/f2-8954.json", audit.B, long)
    require(
        after["binding"] == baseline
        and before["binding"]["model"] == baseline["model"]
        and before["binding"]["parent"] == audit.B,
        "different checkpoint or study",
    )
    native = np.stack((old[:, 3:5], old[:, 8:10]), 1)
    expected = np.stack([native, deployed], 2).astype(np.float64)
    t = t.reshape(40, 2, 8, 256)
    require(
        np.array_equal(t[:, :, 5], native[:, :, 0])
        and np.array_equal(t[:, :, 2:4], deployed)
        and np.array_equal(t[:, 0, 7], old[:, 0]),
        "changed 65K controls",
    )
    # Only deployed NLL. Match the controls before their FP64 normalization correction.
    mid = s.reshape(40, 6, 256)[:, [5, 2]]
    clip = old[:, 0].astype(np.float64)
    header = dict(
        version="capped-16-segments-v1",
        dependencies=dependencies(),
        inputs=[audit.A, audit.B],
        parent=baseline["prior"],
        routes=baseline["ordered_routes"],
        seed=42,
        split="development",
        step=8954,
        arm="F2",
        model=baseline["model"],
        precision="cpu-bf16-fp32",
        alpha=state.alpha("capped", state.cutoff((CROP - 256) // 16)),
    )
    return header, docs, path, expected, mid, clip, mask, routes


@torch.inference_mode()
def measure(views, docs, index):
    cases = []
    audits = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for n in (index * 2, index * 2 + 1):
            worlds = []
            for j in (0, 1):
                merged = np.concatenate([docs[n ^ j][:REMOTE], docs[n][REMOTE:]])
                x = torch.from_numpy(merged.astype(np.int64))[None]
                past = views[0][0].commit(x[:, :-256])
                results = [
                    forward.policy(model, trial, x, past, audit=index in ORDER)
                    for model, trial in views
                ]
                native, cued = [r[1] for r in results]
                flags = (native != cued).any(-1)[0].tolist()
                audits.append(
                    dict(
                        route=prior.score.routing(flags, native, cued),
                        checked=[r[2] for r in results],
                    )
                )
                worlds.append(
                    torch.stack([r[0] for r in results]).float().cpu().numpy()
                )
                del past
            cases.append(np.stack(worlds))
    return dict(
        index=index,
        checks=audits,
        data=base64.b64encode(
            np.stack(cases).astype("<f4", copy=False).tobytes()
        ).decode("ascii"),
    )


def unpack(index, record, expected, mask, routes):
    require(
        set(record) == {"index", "checks", "data"}
        and type(record["index"]) is int
        and record["index"] == index
        and 0 <= index < 20
        and len(record["checks"]) == 4,
        "wrong record",
    )
    x = (
        np.frombuffer(base64.b64decode(record["data"], validate=True), dtype="<f4")
        .reshape(2, 2, 2, 3, 2, 256)
        .astype(np.float64)
    )
    stats.validate(x, (2, 2, 2, 3, 2, 256))
    start = index * 2
    require(
        np.array_equal(x[:, :, :, 0], expected[start : start + 2]),
        "changed deployment likelihoods",
    )
    for i, item in enumerate(record["checks"]):
        require(
            item["route"] == routes[index * 4 + i] and len(item["checked"]) == 2,
            "changed ordered pages",
        )
        n, j = divmod(i, 2)
        common = ~np.repeat(mask[start + n, j], 32)
        require(
            np.array_equal(x[n, j, 0][..., common], x[n, j, 1][..., common]),
            "equal routes produced different scores",
        )
        for policy in item["checked"]:
            require(len(policy) == 3, "not all weights measured")
            for r in policy:
                require(r["calls"] == 1, "wrong partition count")
                if index in ORDER:
                    ref = r["reference"]
                    require(
                        r["mutated"] is True
                        and 0 <= ref["count_error"] < 2.0
                        and 0 <= ref["peak"] < 1e6
                        and all(
                            0 <= ref["normalized"][k] < 4.00001e-5
                            for k in ("values", "mass")
                        ),
                        "bad numerical receipt",
                    )
                else:
                    require(set(r) == {"calls"}, "unexpected diagnostics")
    return x


def run(root, pilot, archive, short, long, private, receipt=None, replay=False):
    header, docs, path, expected, mid, clip, mask, routes = material(
        root, pilot, archive, short, long
    )
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        f = private / parent.FILES[0]
        if not f.exists():
            require(
                not private.is_symlink()
                and receipt is None
                and not any(private.iterdir()),
                "invalid private storage",
            )
            custody.emit(f, header)
    stored, chain = parent.snapshot(private, receipt, replay)
    require(stored[0] == header, "changed bindings")
    arrays = [unpack(i, r, expected, mask, routes) for i, r in enumerate(stored[1:])]
    if len(arrays) < 20:
        require(not replay, "missing pairs")
        net, ident = parent.load(path, header["model"], CROP)
        require(
            ident["cycle"] == 4
            and ident["arm"] == "F2"
            and ident["step"] == 8954
            and ident["seed"] == 42,
            "incorrect checkpoint",
        )
        views = [(m, reader.view(m)) for m in (net, cue.view(net))]
        for i in range(len(arrays), 20):
            record = measure(views, docs, i)
            arrays.append(unpack(i, record, expected, mask, routes))
            f = private / parent.FILES[i + 1]
            custody.emit(f, record)
            require(custody.consume(chain, f) == record, "changed payload")
            stored.append(record)
            print(
                i + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )
    audits = [
        c["reference"]
        for f in stored[1:]
        for r in f["checks"]
        for a in r["checked"]
        for c in a
        if "reference" in c
    ]
    require(len(audits) == 48, "not all numerical audits recorded")
    return dict(
        binding=header,
        receipt=chain.hexdigest(),
        audit=dict(
            sequences=80,
            forward_interventions=480,
            reference_and_mutation=len(audits),
            max_abs=max(a["peak"] for a in audits),
            max_count_error=max(a["count_error"] for a in audits),
            max_relative={
                k: max(a["normalized"][k] for a in audits) for k in ("mass", "values")
            },
        ),
        **stats.aggregate(np.concatenate(arrays), mid, clip),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "archive", "short", "long", "private"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
