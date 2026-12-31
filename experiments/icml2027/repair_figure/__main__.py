"""Verify both outputs by default. Use --render to regenerate the figure and table."""

import argparse
from hashlib import sha256
from pathlib import Path

from .records import inputs, records
from .render import csv_bytes, svg_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    write = parser.parse_args().render
    rows = records(*inputs())
    for ext, raw in (("svg", svg_bytes(rows)), ("csv", csv_bytes(rows))):
        target = Path(__file__).resolve().with_name("repair-8954." + ext)
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise SystemExit(f"Unsafe target for {target.name}")
        if write:
            target.unlink(missing_ok=True)
            with target.open("xb") as stream:
                stream.write(raw)
        if not target.is_file() or target.read_bytes() != raw:
            raise SystemExit(f"Rebuild {target.name} with --render")
        print(sha256(raw).hexdigest(), target.name)


if __name__ == "__main__":
    main()
