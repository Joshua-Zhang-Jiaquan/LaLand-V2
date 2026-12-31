"""Recheck only the two registered continuous-history diagnostics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from suffix_verify.causal import require
from suffix_verify.report import compare
from . import lookup, paired

HERE = Path(__file__).resolve().parent.parent
PIN = "9674c4431876f9ecf7a23c2b0fa72a079a522abf778d08561ee295fb7b704a6b"
FIRST = "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073"
PROFILE = "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98"


REPORTS = {
    8954: (PIN, FIRST, PROFILE),
    10882: (
        "a7be8088cf89cb7c1d090abb5f7065a8d656596d9c47e50513187c6e9fed66c0",
        "3a8fc155c85a1c7014b1f7b41f6f617746ec3202f525650fe490093dc5f996ee",
        "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982",
    ),
}


def header(summary, step=8954):
    require(type(step) is int and step in REPORTS, "unregistered step")
    pin, archive, profile = REPORTS[step]

    def sha(name):
        return sha256((HERE / name).read_bytes()).hexdigest()

    raw = summary.read_bytes()
    require(sha256(raw).hexdigest() == pin, "wrong history report")
    report = json.loads(raw)
    compare(
        dict(
            plan=sha("suffix_history/DESIGN.md"),
            implementation=sha("suffix_history/run.py"),
            methods={
                k: sha("suffix_cache/" + k)
                for k in ("engine.py", "index.py", "oracle.py")
            },
            inputs=sha("source_65/inputs.json"),
            archive=archive,
            profile=profile,
            step=step,
            split="training diagnostic",
            shape=[110, 65536],
            targets=28160,
            pairs=55,
            draws=10000,
            seed=42,
            endpoint="F2_native16.posterior_length",
            eligible_for_selection=False,
        ),
        report["binding"],
    )
    return report


def verify(root, pilot, folder, summary, step=8954):
    expected = header(summary, step)
    _, archive, profile = REPORTS[step]
    from suffix_history.run import material

    ids, neural, layout = material(
        root,
        pilot,
        step,
        folder,
        folder.with_name(folder.name + ".json"),
        archive,
        HERE / f"window_gain/evidence/windows-{step}.json",
        profile,
    )
    require(layout == paired.LAYOUT, "changed pair order")
    cache, older, counts = lookup.rebuild(ids)
    audit = dict(expected["audit"])
    require(
        0 <= audit.pop("max_abs_loss") < 1e-10
        and 0 <= audit.pop("max_abs_product_residual") < 1e-9,
        "failed source diagnostics",
    )
    compare(counts, audit)
    return paired.verify(expected, neural, cache, older)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "pilot", "folder", "summary"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--step", type=int, choices=tuple(REPORTS), default=8954)
    result = verify(**vars(parser.parse_args()))
    print(
        "Matched all 384 estimates and intervals, voting counts, omissions and gates."
    )
    for k in sorted(paired.GROUPS):
        keys = ("posterior_length", "posterior_swap", "fixed_length", "over_fixed")
        print(k, {name: result[k][name] for name in keys})
