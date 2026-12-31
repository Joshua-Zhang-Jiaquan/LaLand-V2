"""Replay fixed trained scores on the matched 236-document development panel."""

import argparse
import json
from pathlib import Path
import numpy as np

from donor_65.members import read, sha
from suffix_cache.engine import N, check
from suffix_transfer import run as tr
from . import HERE, PLAN, annotate, decompose, lexical

TRANSFER = "9b4f8c8b530a7cfef2fa0519fd7244d8b7410209cb87566df7e9e87b068bc4a8"


def protocol():
    check(
        sha(HERE / "DESIGN.md") == PLAN
        and all(
            sha(HERE.parent / "suffix_cache" / f) == v for f, v in tr.SOURCE.items()
        ),
        "plan or suffix source drift",
    )
    return dict(
        protocol=PLAN,
        analysis=sha(HERE / "__init__.py"),
        seed=42,
        draws=10000,
        index=tr.SOURCE,
    )


def run(root, pilot, archive):
    meta = protocol()
    source = read(tr.HERE / "paired-8834.json", TRANSFER)
    check(
        source["analysis"] == sha(Path(tr.__file__))
        and source["priors"] == tr.PUBLIC
        and source["split"] == "development"
        and source["step"] == 8834,
        "development source",
    )
    arms = {a: tr.restore(root, pilot, archive, a) for a in tr.PUBLIC}
    ids = arms["F2"][0]
    check(
        ids.shape == (tr.DOCS, 16384) and np.array_equal(ids, arms["F1"][0]),
        "reader mismatch",
    )
    masks = lexical(ids)
    ref = source["coverage"]["16384"]["all"]
    check(
        int(masks["entry"].sum()) == ref["active"]
        and int(masks["correct"].sum()) == ref["correct"],
        "coverage drift",
    )
    left, right = (arms[a][1] for a in ("F1", "F2"))
    reference = tr.summarize({"all": left.mean(1) - right.mean(1)})["all"]
    old = source["contrasts"]["cue"]
    check(
        all(abs(reference[k] - old[k]) < 1e-12 for k in ("mean", "median"))
        and np.allclose(reference["ci95"], old["ci95"], rtol=0, atol=1e-12),
        "paired contrast changed",
    )
    terms = decompose(left - right, masks)
    result = tr.summarize({k: x.mean(1) for k, x in terms.items()})
    check(
        abs(result["all"]["mean"] - old["mean"]) < 1e-12
        and np.allclose(result["all"]["ci95"], old["ci95"], rtol=0, atol=1e-12),
        "loss drift",
    )
    return dict(
        **meta,
        study=sha(Path(__file__)),
        split="development",
        step=8834,
        reference=TRANSFER,
        documents=tr.DOCS,
        targets=tr.DOCS * N,
        view="native16_cue",
        contrast="F1_minus_F2",
        primary="no_entry",
        positive_lower=result["no_entry"]["ci95"][0] > 0,
        results=annotate(result, terms, masks),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "archive"):
        p.add_argument("--" + name, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
