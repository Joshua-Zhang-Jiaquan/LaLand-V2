"""Score the original development suffixes. Each private document can be recovered by receipt."""

import argparse
from base64 import b64decode, b64encode
import json
from pathlib import Path
import sys

import numpy as np
import torch

from address_state import analysis as registered
from address_state import policy as controls
from donor_65.members import require, sha, read
from distant_sums import custody
from remote_cues import __main__ as parent
from window_gain import digest
from . import stats, scoring, qualify

HERE = qualify.HERE
REFERENCE = "7402334c4f1f3bef4f07b6ffd4f2009bb936b257f20ebce66444b0018c3fb521"
PROOF = "5e8c0b74089347c9d2171bfdf025ed0bdcf7fbbe300a25a0e4956aa398139cbe"


def validate(proof, arm):
    require(
        proof["implementation"] == qualify.signature()
        and proof["positions"] == 768
        and proof["seed"] == 42
        and proof["split"] == "training"
        and proof["torch"] == str(torch.__version__)
        and proof["numpy"] == str(np.__version__)
        and set(proof["readers"]) == set(qualify.ARMS)
        and arm in qualify.ARMS,
        "unverified training checks",
    )
    for name, r in proof["readers"].items():
        require(
            r["checkpoint"] == qualify.binding(name)["identity"]["checkpoint"]
            and len(r["checks"]) == 3
            and sum(c["changed"] for c in r["checks"]) > 0
            and all(
                c["dense_positions"] == 32
                and c["verified_primary"] is True
                and c["mutations_checked"] == 1
                and c["projected"] == 256
                and c["denoise"] == 1
                and c["logits"] == 4
                and 0 <= c["nats_error"] < 2e-5
                and 0 <= c["norm_error"] < 1e-12
                and 0 <= c["probability_error"] < 1e-12
                for c in r["checks"]
            ),
            "incomplete qualification",
        )


def material(root, pilot, archive, arm):
    proof = read(HERE / "training.json", PROOF)
    validate(proof, arm)
    key = f"{arm}-8834"
    original = read(HERE.parent / "address_state" / "replay.json", REFERENCE)
    require(
        original["pin"] == registered.PINS
        and original["panel"] == registered.PANEL
        and original["code"]
        == {
            k: sha(HERE.parent / "address_state" / k)
            for k in ("policy.py", "analysis.py")
        },
        "prior design or panel changed",
    )
    prior = registered.load(archive, key)
    old = qualify.binding(arm)
    expected = old["identity"]["checkpoint"]
    _, header, docs, _ = parent.verified(root, pilot, 8834, arm, expected)
    require(
        header == old and len(docs) == registered.TOTAL,
        "archived reader or source mismatch",
    )
    binding = dict(
        version="shared-pointer-v1",
        precision="cpu-bf16",
        split="development",
        proof=PROOF,
        reference=REFERENCE,
        prior=registered.PINS[key],
        model=header["identity"],
        panel=registered.PANEL,
        inputs=header["evidence"],
        implementation=digest(
            [
                sha(Path(f))
                for f in (
                    __file__,
                    stats.__file__,
                    parent.__file__,
                    registered.__file__,
                    controls.__file__,
                )
            ]
        ),
    )
    return binding, docs, prior, original["results"][key]


def packet(n, raw, measure):
    require(raw.shape == (4, 8, 32) and raw.dtype == np.float64, "bad observation")
    return dict(
        ordinal=n,
        likelihood=b64encode(raw.astype("<f8", copy=False).tobytes()).decode("ascii"),
        measures=measure,
    )


def unpack(n, row, prior):
    require(
        set(row) == {"ordinal", "likelihood", "measures"}
        and type(row["ordinal"]) is int
        and row["ordinal"] == n,
        "wrong order",
    )
    y = (
        np.frombuffer(b64decode(row["likelihood"], validate=True), dtype="<f8")
        .copy()
        .reshape(4, 8, 32)
    )
    require(np.isfinite(y).all() and y.min() >= -1e-10, "invalid likelihood")
    changed = np.asarray(prior["cued"]["redirected"])
    scoring.verify_baseline(y, prior)
    require(
        row["measures"]
        == dict(
            denoise=1,
            logits=4,
            projected=256,
            changed=int(changed.sum()),
            max_deployment_delta=float(np.abs(y[0] - y[2]).max()),
        )
        and np.array_equal(y[0, ~changed], y[1, ~changed]),
        "branch or cost changed",
    )
    return y


def gate_check(before, after):
    for part in stats.PARTS:
        ref = before[part]
        results = after["results"][part]
        for k in ("native", "short", "terminal", "address_mix", "context_mix", "cued"):
            actual = results["nll"]["deployed_cued" if k == "cued" else k]
            require(abs(actual - ref["nll"][k]) < 1e-11, "wrong control loss")
        left = ref["gains"]["cued_minus_address_mix"]
        right = results["contrasts"]["address_mix_gain"]
        require(
            abs(left["mean"] - right["mean"]) < 1e-11
            and np.allclose(left["ci95"], right["ci95"], rtol=0, atol=1e-11),
            "changed paired estimate",
        )


def study(root, pilot, archive, private, arm, receipt=None, replay=False):
    require(torch.get_num_threads() == 1, "one CPU thread")
    header, docs, prior, reference = material(root, pilot, archive, arm)
    if not replay:
        private.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "invalid initial archive",
            )
            custody.emit(private / "bind.json", header)
    saved, chain = parent.snapshot(private, receipt, replay)
    require(saved[0] == header, "source mismatch")
    if len(saved) != len(parent.FILES):
        require(not replay, "incomplete replay")
        net, cued = qualify.models(root, arm)
    data = []
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for n, (item, old) in enumerate(zip(docs, prior, strict=True)):
            if n + 1 < len(saved):
                row = saved[n + 1]
            else:
                x = parent.layout.dev._tensor(net, item[None, :])
                raw, r = scoring.score(net, cued, x, old)
                row = packet(n, raw, r)
                unpack(n, row, old)
                path = private / parent.FILES[n + 1]
                custody.emit(path, row)
                require(custody.consume(chain, path) == row, "changed emission")
                print(
                    n + 1,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            data.append(unpack(n, row, old))
    means, info = stats.observations(np.stack(data), prior)
    results = stats.summary(means, info, registered.bootstrap())
    gate_check(reference, results)
    output = dict(
        binding=header,
        receipt=chain.hexdigest(),
        documents=len(prior),
        domains=4,
        targets=len(prior) * 256,
        seed=42,
        draws=10000,
        **results,
    )
    return output, means


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "archive", "private"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=qualify.ARMS)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    output, _ = study(**vars(parser.parse_args()))
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
