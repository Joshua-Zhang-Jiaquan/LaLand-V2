"""Revalidate the matched development controls without model inference."""

from pathlib import Path
import numpy as np
from pointer_posterior.crop import run as crop, values
from donor_65.members import read
from .engine import check

SHORT = "5e6e47ba3a7d2dc0f0ce259c0db7a85e66eb216cb4a27a8b188e75fe4d8811fa"


def material(root, pilot, archive, short, long):
    here = Path(__file__).resolve().parents[1]
    audited = read(here / "pointer_posterior/crop/f2-8954.json", SHORT)
    binding, _, cuts, schedule, full, four = crop.material(root, pilot, archive, long)
    rows, chain = crop.parent.snapshot(short, audited["receipt"], True)
    check(
        len(rows) == 21
        and rows[0] == binding == audited["binding"]
        and audited["receipt"] == chain.hexdigest(),
        "crop receipt",
    )
    medium = np.concatenate(
        [crop.verify(i, packet, schedule) for i, packet in enumerate(rows[1:])]
    )
    result = crop.report(medium, full, four)
    check(all(audited[k] == v for k, v in result.items()), "crop aggregate")
    check(
        audited["seed"] == 42
        and audited["split"] == "development"
        and audited["targets"] == 10240
        and binding["arm"] == "F2"
        and binding["step"] == 8954,
        "unregistered panel",
    )
    source = crop.prior
    docs, path, pin, _, _ = crop.cue.packet(
        root, pilot, archive, here / "donor_65/evidence/f2-8954.json", source.PRIOR
    )
    check(pin == binding["model"] and len(docs) == 40, "other model")
    ids = np.stack(docs)
    check(
        ids.shape == (40, 65536)
        and np.array_equal(ids[:, -16384:], np.stack([x.numpy() for x in cuts])),
        "misaligned IDs",
    )
    distributions = np.stack(
        [values(x)["cued"].reshape(40, 256) for x in (medium, full)]
    )
    check(
        distributions.shape == (2, 40, 256) and distributions.dtype == np.float64,
        "wrong predictor",
    )
    return ids, distributions, pin
