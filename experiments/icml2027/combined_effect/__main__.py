"""Render a pinned D2 arithmetic envelope and optional timing and agreement records."""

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
    combined = dict(arithmetic=envelope(args.arithmetic, args.sha256))
    links = {"Graph arithmetic": BASE["arithmetic"], "Combined arithmetic": args.sha256}
    proof = None
    for name in ("timing", "matches"):
        path, digest = getattr(args, name), getattr(args, name + "_sha256")
        if (path is None) != (digest is None):
            p.error("supply both a file and a SHA-256 for " + name)
        if path is not None and name == "timing":
            combined[name] = envelope(path, digest)
            links.update({"Graph timing": BASE[name], "Combined timing": digest})
        elif path is not None:
            proof = read(path, digest)
            links["Agreement projection"] = digest
    print(report(combined, proof))
    print("\n## Input SHA-256 digests\n")
    for name, digest in links.items():
        print(f"- {name} `{digest}`")


if __name__ == "__main__":
    main()
