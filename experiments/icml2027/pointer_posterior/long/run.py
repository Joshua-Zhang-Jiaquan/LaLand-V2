"""Private 65K pair archive. Public output contains only aggregate scores and receipts."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from cued_65 import check as cue, contrast
from donor_65.members import require, sha, read, REMOTE, CROP
from donor_65 import run as parent
from distant_sums import custody
from window_gain import digest
from .. import qualify, scoring, panel, probability
from . import aggregate, score

HERE = Path(__file__).resolve().parent
CUE = "5fd2ac822fadb0fb3b91441a2c76f33f0248b174c218e589b1e271522a0207c2"
PRIOR = "f4bd025d5ae253bae7865ed415253c062ec1fbdc2a85d9a9c22b16be4605e826"


def material(root, pilot, archive):
    proof = read(HERE.parent / "training.json", panel.PROOF)
    panel.validate(proof, "F2")
    source = read(HERE.parents[1] / "cued_65/evidence/f2-8954.json", CUE)
    require(
        source["parent"] == PRIOR
        and source["source"] == cue.source()
        and source["split"] == "development"
        and source["seed"] == 42
        and source["arm"] == "F2"
        and source["step"] == 8954,
        "cue receipt",
    )
    docs, path, pin, old, flags = cue.packet(
        root, pilot, archive, HERE.parents[1] / "donor_65/evidence/f2-8954.json", PRIOR
    )
    require(source["checkpoint"] == pin, "reader changed")
    routes = []
    decisions = np.empty((40, 2, 8, 3), dtype=np.bool_)
    for i in range(40):
        for world in (0, 1):
            x = np.concatenate((docs[i ^ world][:REMOTE], docs[i][REMOTE:]))
            tokens = torch.from_numpy(x.astype(np.int64))
            choice, audit, ordered = cue.resolve(tokens)
            pos = torch.arange((CROP - 256) // 16, CROP // 16, 2)
            native, primary = cue.coverage.decide(tokens.int().view(1, -1, 16), pos, {})
            require(torch.equal(ordered, primary), "changed reference routes")
            routes.append(score.routing(choice[:, 0].tolist(), native, primary))
            require(
                np.array_equal(audit, flags[i, [0, 1 + 2 * world, 2 + 2 * world]]),
                "support drift",
            )
            decisions[i, world] = choice
    require(
        digest(decisions.tolist()) == source["gate_digest"]
        and contrast.aggregate(old, decisions) == source["results"],
        "changed cue aggregate",
    )
    redirects = decisions[:, :, :, 0]
    deployed = contrast.reconstruction(old, redirects)
    header = dict(
        version="shared-pointer-65-v1",
        model=pin,
        prior=PRIOR,
        cue=CUE,
        proof=panel.PROOF,
        decisions=source["gate_digest"],
        ordered_routes=digest(routes),
        seed=42,
        precision="cpu-bf16",
        split="development",
        step=8954,
        arm="F2",
        implementation=digest(
            [
                sha(Path(f))
                for f in (
                    HERE / "DESIGN.md",
                    __file__,
                    score.__file__,
                    aggregate.__code__.co_filename,
                    scoring.__file__,
                    score.bind.__code__.co_filename,
                    qualify.__file__,
                    panel.__file__,
                    probability.__file__,
                )
            ]
        ),
    )
    return header, docs, path, old, deployed, redirects, routes


def packet(i, x, audits):
    return dict(
        ordinal=i,
        payload=base64.b64encode(x.astype("<f8", copy=False).tobytes()).decode("ascii"),
        audits=audits,
    )


def unpack(i, row, old, deployed, redirects, routes):
    require(
        set(row) == {"ordinal", "payload", "audits"}
        and type(row["ordinal"]) is int
        and row["ordinal"] == i
        and len(row["audits"]) == 4,
        "bad pair ordinal or payload",
    )
    data = np.frombuffer(
        base64.b64decode(row["payload"], validate=True), dtype="<f8"
    ).reshape(2, 2, 8, 8, 32)
    require(np.isfinite(data).all() and (data >= -1e-10).all(), "invalid observations")
    for position, audit in enumerate(row["audits"]):
        slot, world = divmod(position, 2)
        n = i * 2 + slot
        require(
            audit["routing"] == routes[2 * n + world],
            "redirect mask or ordered pages changed",
        )
        x = data[slot, world]
        delta = float(np.abs(x[2] - x[0]).max())
        require(
            audit["denoise"] == 1
            and audit["projected"] == 256
            and audit["logits"] == 4
            and audit["changed"] == int(redirects[n, world].sum())
            and audit["max_deployment_delta"] == delta,
            "call totals",
        )
        original = 3 + world * 5
        require(
            np.array_equal(x[2:4].reshape(2, 256), deployed[n, world])
            and np.array_equal(x[5].ravel(), old[n, original])
            and np.array_equal(x[7].ravel(), old[n, 0]),
            "deployed predictions changed",
        )
        require(
            np.array_equal(x[0, ~redirects[n, world]], x[1, ~redirects[n, world]]),
            "inconsistent pointer",
        )
        if i in (0, 10):
            require(
                audit["verified_primary"] is True
                and audit["dense_positions"] == 32
                and audit["mutations_checked"] == 1
                and 0 <= audit["probability_error"] < 1e-12
                and 0 <= audit["norm_error"] < 1e-12
                and 0 <= audit["nats_error"] < 2e-5,
                "arithmetic or causal audit",
            )
    return data


def run(root, pilot, archive, private, receipt=None, replay=False):
    header, docs, path, old, deployed, redirects, routes = material(
        root, pilot, archive
    )
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        bind = private / parent.FILES[0]
        if not bind.exists():
            require(
                receipt is None
                and not private.is_symlink()
                and not any(private.iterdir()),
                "wrong private store",
            )
            custody.emit(bind, header)
    saved, chain = parent.snapshot(private, receipt, replay)
    require(saved[0] == header, "different setup")
    data = [
        unpack(i, r, old, deployed, redirects, routes) for i, r in enumerate(saved[1:])
    ]
    if len(data) < 20:
        require(not replay, "incomplete archive")
        net, identity = parent.load(path, header["model"], CROP)
        require(
            identity["arm"] == "F2"
            and identity["step"] == 8954
            and identity["cycle"] == 4,
            "unexpected reader",
        )
        cued = cue.reader.view(net)
        for i in range(len(data), 20):
            row = packet(i, *score.pair(net, cued, docs, i))
            result = unpack(i, row, old, deployed, redirects, routes)
            item = private / parent.FILES[i + 1]
            custody.emit(item, row)
            require(custody.consume(chain, item) == row, "receipt mismatch")
            data.append(result)
            saved.append(row)
            print(
                i + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )
    audits = [a for row in saved[1:] for a in row["audits"] if "dense_positions" in a]
    require(len(audits) == 8, "audit count")
    samples = np.concatenate(data)
    return dict(
        binding=header,
        receipt=chain.hexdigest(),
        checked_sequences=len(audits),
        checked_dense_tokens=sum(r["dense_positions"] for r in audits),
        max_dense_discrepancy=max(r["nats_error"] for r in audits),
        max_abs_cued_adjustment=float(
            np.abs(samples[:, :, 0] - samples[:, :, 2]).max()
        ),
        max_abs_native_adjustment=float(
            np.abs(samples[:, :, 4] - samples[:, :, 5]).max()
        ),
        max_abs_crop_adjustment=float(
            np.abs(samples[:, :, 6] - samples[:, :, 7]).max()
        ),
        **aggregate(samples, redirects),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "archive", "private"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
