"""Verify the two checked-in files. Use --render to regenerate them."""

import argparse
from hashlib import sha256
from pathlib import Path

from .records import inputs, records
from .render import draw, tabulate


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    write = parser.parse_args().render
    rows = records(*inputs())
    for suffix, raw in (("svg", draw(rows)), ("csv", tabulate(rows))):
        path = Path(__file__).resolve().with_name("shared-9728." + suffix)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SystemExit(f"Unsafe output path for {path.name}")
        if write:
            path.unlink(missing_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
        if not path.is_file() or path.read_bytes() != raw:
            raise SystemExit(f"Rebuild {path.name} with --render")
        print(sha256(raw).hexdigest(), path.name)


if __name__ == "__main__":
    main()
