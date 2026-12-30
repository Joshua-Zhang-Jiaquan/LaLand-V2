"""Default to verifying the two checked-in deliverables without writing."""

import argparse
import hashlib
from pathlib import Path

from .records import records
from .render import draw, tabulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="replace local SVG and CSV")
    args = parser.parse_args()
    rows = records()
    for name, content in (("nominees.svg", draw(rows)), ("nominees.csv", tabulate(rows))):
        target = Path(__file__).resolve().with_name(name)
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise SystemExit(f"Unsafe output path for {name}")
        if args.render:
            # Replace the directory entry without modifying a second hard link.
            target.unlink(missing_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
        if not target.is_file() or target.read_bytes() != content:
            raise SystemExit(f"Rebuild {name} using --render")
        print(hashlib.sha256(content).hexdigest(), name)


if __name__ == "__main__":
    main()
