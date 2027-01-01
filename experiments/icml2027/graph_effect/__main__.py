"""Render one replay arithmetic envelope and optional timing evidence."""
from argparse import ArgumentParser
from pathlib import Path

from . import BASE, envelope, read
from .table import report


def main():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--arithmetic", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--timing", type=Path)
    p.add_argument("--timing-sha256")
    p.add_argument("--matches", type=Path)
    p.add_argument("--matches-sha256")
    args = p.parse_args()
    graph = dict(arithmetic=envelope(args.arithmetic, args.sha256))
    proof = None
    links = {"Replay arithmetic": args.sha256, "Control arithmetic": BASE["arithmetic"]}
    for name in ("timing", "matches"):
        path, digest = getattr(args, name), getattr(args, name + "_sha256")
        if (path is None) != (digest is None):
            p.error("supply both the " + name + " file and its SHA-256")
        if path is not None:
            if name == "timing":
                graph[name] = envelope(path, digest)
                links.update({"Replay timing": digest, "Control timing": BASE[name]})
            else:
                proof = read(path, digest)
                links["Agreement projection"] = digest
    print(report(graph, proof))
    print("\n## Input SHA-256 digests\n")
    for name, digest in links.items():
        print(f"- {name} `{digest}`")


if __name__ == "__main__":
    main()
