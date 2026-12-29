"""One CPU thread. Synthetic conditional addresses and exploratory layout evaluation only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch

from bridge_probe import conditional, index
from chain_pointer import fixtures as synthetic, reader, receipts
from layout_transfer import adapters, panel, score, summary
from . import layout, fresh
from .gate import require


PINS = {
    "gate.py": "981042ca9e1fd8e48f727e586cfead79dc38a64334fdc582b16f6b5f39e9a457",
    "fixtures.py": "ea9ddb52a19d66b6251762cdad2c7dc4424eeb0265c2dba2bb5875e52834c542",
}
PUBLIC = "f69e04757b7048410284c1005464015f5a69ca928ac96f4e8c8aecec9b662e7b"
OLD = "a8fdf05e06108bae193ae74a1df4ed57bb6de6ff813fbbcd19fe63c6efdb38e0"


def source():
    base = Path(__file__).parent
    files = {p.name: p for p in base.glob("*.py")}
    files["DESIGN.md"] = base / "DESIGN.md"
    files.update(
        {
            m.__name__: Path(m.__file__)
            for m in (
                synthetic,
                reader,
                receipts,
                adapters,
                panel,
                score,
                summary,
                conditional,
                index,
            )
        }
    )
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    require(
        all(hashes[key] == expected for key, expected in PINS.items())
        and receipts.STATE == PUBLIC
        and panel.PIN == OLD,
        "frozen design mismatch",
    )
    return hashes


def replay():
    require(
        torch.get_num_threads() == 1 and torch.empty(()).device.type == "cpu" and __debug__,
        "one CPU thread with checks enabled required",
    )
    pins = source()
    net = receipts.synthetic_reader()
    out = dict(
        version="synthetic-evidence-guard-1",
        scope="exploratory_address_only",
        generation=False,
        fit=False,
        checkpoint=False,
        model=PUBLIC,
        sources=pins,
        torch=str(torch.__version__),
        fresh=fresh.measure(net),
        layout=layout.measure(net),
    )
    require(source() == pins and receipts.fingerprint(net) == PUBLIC, "source or state changed")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    require(args.out is None or not args.out.exists(), "use a new output")
    payload = (
        json.dumps(replay(), sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        + b"\n"
    )
    if args.verify:
        require(payload == args.verify.read_bytes(), "replay disagrees")
    else:
        with args.out.open("xb") as f:
            f.write(payload)
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
