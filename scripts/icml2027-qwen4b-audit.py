"""Audit one pinned Qwen3.5-4B snapshot. This does not certify long-context inference."""

import argparse
import json
from pathlib import Path
import runpy

from confirmation_training.binding import bind
from qwen4b import PRIMARY, BASE, manifest, verify_snapshot


def audit(folder, model):
    lib = runpy.run_path(str(Path(__file__).with_name("icml2027-qwen9b-audit.py")))
    tensors = bind(lib["tensors"], SHARDS=manifest(model)["shards"])
    execute = bind(
        lib["audit"], tensors=tensors, verify_snapshot=lambda f: verify_snapshot(f, model)
    )
    return execute(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", choices=[PRIMARY, BASE], default=PRIMARY)
    a = p.parse_args()
    print(json.dumps(audit(a.folder, a.model), sort_keys=True, indent=2))
