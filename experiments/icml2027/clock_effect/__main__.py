"""Render authenticated generated D2 clock reuse results."""
from argparse import ArgumentParser

from graph_effect import envelope, read
from . import BASE
from .table import report


def main():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--arithmetic", required=True)
    p.add_argument("--sha256", required=True)
    for name in ("timing", "matches"):
        p.add_argument("--" + name)
        p.add_argument("--" + name + "-sha256")
    args = p.parse_args()
    files = {"arithmetic": envelope(args.arithmetic, args.sha256)}
    pins = {"arithmetic": args.sha256}
    proof = None
    for key in ("timing", "matches"):
        path, digest = getattr(args, key), getattr(args, key + "_sha256")
        if (path is None) != (digest is None):
            p.error("supply both a file and a SHA-256 for " + key)
        if path is not None:
            pins[key] = digest
            if key == "matches":
                proof = read(path, digest)
            else:
                files[key] = envelope(path, digest)
    print(report(files, proof))
    print("\n## Public file SHA-256 digests\n")
    for name, group in (("Combined", BASE), ("Clock", pins)):
        for key, digest in group.items():
            print(f"- {name} {key} `{digest}`")


if __name__ == "__main__":
    main()
