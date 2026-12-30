"""Verify the matched SVG and CSV by default. Opt in to creating a new pair."""

import argparse
from hashlib import sha256
from pathlib import Path

from .records import load
from .render import draw, tabulate


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source", type=Path, help="A later four-arm public snapshot")
    p.add_argument("--sha256", help="Independent raw file SHA-256 for --source")
    p.add_argument("--prior", nargs=2, action="append", default=[], metavar=("PATH", "SHA256"),
                   help="Also check an intervening report in chronological order")
    p.add_argument("--render", action="store_true", help="Write the verified snapshot pair")
    args = p.parse_args()
    try:
        doc = load(args.source, args.sha256, args.prior)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    for ext, content in (("svg", draw(doc)), ("csv", tabulate(doc))):
        path = Path(__file__).resolve().with_name(f"trends-{doc['last']}.{ext}")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SystemExit(f"Unsafe output for {path.name}")
        if args.render:
            path.unlink(missing_ok=True)
            with path.open("xb") as handle:
                handle.write(content)
        if not path.is_file() or path.read_bytes() != content:
            raise SystemExit(f"Rebuild {path.name} with --render")
        print(sha256(content).hexdigest(),path.name)


if __name__ == "__main__":
    main()
