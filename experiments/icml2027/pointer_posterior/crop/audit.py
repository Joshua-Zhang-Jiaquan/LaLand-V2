"""Independent probability-space check of the matched development contrasts."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
A = "5e6e47ba3a7d2dc0f0ce259c0db7a85e66eb216cb4a27a8b188e75fe4d8811fa"
B = "29da50be583b7d8ac2755b1ed0eaf23e61d865669a6d0433c393f2424cdca9de"


def read(path, pin, folder):
    text = path.read_bytes()
    if sha256(text).hexdigest() != pin:
        raise ValueError("changed summary")
    data = json.loads(text)
    h = sha256()
    buffers = []
    for i in range(-1, 20):
        name = "bind.json" if i < 0 else f"pair-{i:02d}.json"
        f = folder / name
        if not f.is_file() or f.is_symlink():
            raise ValueError("missing record")
        saved = f.read_bytes()
        h.update((sha256(saved).hexdigest() + "  " + name + "\n").encode())
        obj = json.loads(saved)
        if i < 0:
            if obj != data["binding"]:
                raise ValueError("changed binding")
        else:
            if obj["ordinal"] != i:
                raise ValueError("wrong order")
            buffers.append(
                np.frombuffer(
                    base64.b64decode(obj["payload"], validate=True), dtype="<f8"
                )
            )
    if h.hexdigest() != data["receipt"]:
        raise ValueError("changed receipt")
    return data, np.concatenate(buffers)


def probabilities(raw):
    left, right = np.exp(-raw[:, 0]), np.exp(-raw[:, 1])
    m = (left + right) / 2
    out = dict(native=raw[:, 4], cued=raw[:, 0], static=-np.log(m))
    for mode, width in (("reset", 32), ("posterior", 256)):
        p, q = (z.reshape(-1, width) for z in (left, right))
        x = np.ones((2, len(p))) * 0.5
        losses = np.zeros(p.shape)
        for i in range(width):
            joint = x * np.stack([p[:, i], q[:, i]])
            marginal = joint.sum(0)
            losses[:, i] = -np.log(marginal)
            x = joint / marginal[None, :]
        out[mode] = losses.reshape(left.shape)
    if any(not np.isfinite(s).all() for s in out.values()):
        raise ValueError("bad independent probability")
    return {k: v.reshape(2, 10, 512).mean(2) for k, v in out.items()}


def verify(short, long):
    obj, s = read(HERE / "f2-8954.json", A, short)
    prior, t = read(HERE.parent / "long/f2-8954.json", B, long)
    if obj["binding"]["model"] != prior["binding"]["model"]:
        raise ValueError("unmatched model")
    t = t.reshape(40, 2, 8, 8, 32)[:, 0]
    x, y = probabilities(s.reshape(40, 6, 8, 32)), probabilities(t)
    crop = t[:, 6].reshape(2, 10, -1).mean(-1)
    measurements = {"crop4": crop}
    for k in x:
        measurements.update(
            {
                "loss16_" + k: x[k],
                "loss65_" + k: y[k],
                "gain16_" + k: crop - x[k],
                "gain65_" + k: crop - y[k],
                "length_" + k: x[k] - y[k],
                "extra_" + k: (y["native"] - y[k]) - (x["native"] - x[k]),
                "dominance_" + k: y["native"] - y[k],
            }
        )
    for span, z in (("16", x), ("65", y)):
        measurements["mix_advantage" + span] = z["cued"] - z["static"]
        measurements["reset_advantage" + span] = z["static"] - z["reset"]
    for k in ("reset", "mix"):
        measurements[k + "_by_length"] = (
            measurements[k + "_advantage65"] - measurements[k + "_advantage16"]
        )
    if set(measurements) != set(obj["results"]):
        raise ValueError("comparison inventory")
    idx = np.random.default_rng(42).integers(10, size=(2, 10000, 10))
    for k, z in measurements.items():
        draw = (z[0][idx[0]].mean(1) + z[1][idx[1]].mean(1)) * 0.5
        low, hi = np.percentile(draw, [2.5, 97.5])
        row = obj["results"][k]
        expected = [row["by_domain"][j] for j in ("english", "chinese")] + [
            row["mean"],
            *row["ci95"],
        ]
        if not np.allclose(
            [*z.mean(1), z.mean(), low, hi], expected, atol=1e-12, rtol=0
        ):
            raise ValueError("mismatch in " + k)
    print(
        len(measurements),
        "matched estimates, domain means and intervals independently verified",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("short", "long"):
        p.add_argument("--" + k, required=True, type=Path)
    verify(**vars(p.parse_args()))
