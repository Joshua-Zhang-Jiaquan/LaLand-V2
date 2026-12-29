"""Independently verify the ordinary estimates before interpreting this study."""

from argparse import ArgumentParser
import os
from pathlib import Path

from copy_calibration import fit
from signature_gate import packets as previous

from . import packets, recheck, review


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--selector", type=Path, required=True)
    args = cli.parse_args()
    report = review.load()
    source = report["source"]
    prior = review.prior.load()
    review.need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not fit.torch.cuda.is_initialized()
        and fit.torch.get_num_threads() == 1
        and fit.digest(previous.identity(fit)) == prior["source"]["previous"]
        and args.selector == args.selector.resolve()
        and fit.sha(args.selector) == source["selector"] == fit.audit.ARTIFACT,
        "frozen reader on one CPU thread required",
    )
    root = fit.source._root(args.data)
    review.need(packets.inventory(root, fit) == report["inventory"], "wrong training packets")
    reader = fit.mix.Frozen(args.selector)
    for role in review.ROLES:
        recheck.verify(root, reader, role, report["results"][role]["ordinary"])
        print("verified losses, decision reversions and intervals", role, flush=True)
    review.need(
        fit.sha(args.selector) == source["selector"] and report == review.load(), "changed evidence"
    )


if __name__ == "__main__":
    main()
