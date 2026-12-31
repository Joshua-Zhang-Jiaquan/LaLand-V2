"""Read only the precommitted training diagnostic at step 8,954."""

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


def header(summary):
    def sha(name):
        return sha256((HERE / name).read_bytes()).hexdigest()

    raw = summary.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "wrong history report")
    report = json.loads(raw)
    compare(dict(
        plan=sha("suffix_history/DESIGN.md"), implementation=sha("suffix_history/run.py"),
        methods={k: sha("suffix_cache/" + k) for k in ("engine.py", "index.py", "oracle.py")},
        inputs=sha("source_65/inputs.json"), archive=FIRST, profile=PROFILE,
        step=8954, split="training diagnostic", shape=[110, 65536], targets=28160, pairs=55,
        draws=10000, seed=42, endpoint="F2_native16.posterior_length", eligible_for_selection=False,
    ), report["binding"])
    return report


def verify(root, pilot, folder, summary):
    expected = header(summary)
    from suffix_history.run import material

    ids, neural, layout = material(
        root, pilot, 8954, folder, folder.with_name(folder.name + ".json"),
        FIRST, HERE / "window_gain/evidence/windows-8954.json", PROFILE,
    )
    require(layout == paired.LAYOUT, "changed pair order")
    cache, older, counts = lookup.rebuild(ids)
    audit = dict(expected["audit"])
    require(0 <= audit.pop("max_abs_loss") < 1e-10
            and 0 <= audit.pop("max_abs_product_residual") < 1e-9, "failed source diagnostics")
    compare(counts, audit)
    return paired.verify(expected, neural, cache, older)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "pilot", "folder", "summary"):
        parser.add_argument("--" + name, required=True, type=Path)
    result = verify(**vars(parser.parse_args()))
    print("Matched all 384 estimates and intervals, voting counts, omissions and gates.")
    for k in sorted(paired.GROUPS):
        keys = ("posterior_length", "posterior_swap", "fixed_length", "over_fixed")
        print(k, {name: result[k][name] for name in keys})
