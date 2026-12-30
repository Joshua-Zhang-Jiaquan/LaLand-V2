"""Run the small shared-text 4K diagnostic on a verified local reference."""

import argparse
import json
import sys
from pathlib import Path
from qwen4b import PRIMARY, BASE, verify_snapshot
from qwen4b.diagnostic import cases, load_text, loss, summarize, check, digest

PANEL = "a3c6a92a861ad2d8f3b47816bda943abada4b577ed04054a35c214d36245df44"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "primary", "base"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", choices=(PRIMARY, BASE), default=PRIMARY)
    a = p.parse_args()
    folder = a.primary if a.model == PRIMARY else a.base
    receipt = verify_snapshot(folder, a.model)
    subset = list(cases(a.pilot, a.primary, a.base))
    check(digest([r for r, _ in subset]) == PANEL, "different development panel")
    net = load_text(folder, a.model)
    receipt["text_parameters"] = sum(t.numel() for t in net.parameters())
    rows = []
    for r, seq in subset:
        rows.append((r, loss(net, seq)))
        print(len(rows), "documents scored", file=sys.stderr, flush=True)
    receipt.update(summarize(rows))
    print(json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
