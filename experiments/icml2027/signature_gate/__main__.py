"""Two independent fits and a fixed training-only replay. No development entry point."""

import argparse
import os
from pathlib import Path

from . import packets, trial
from .core import require


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    subs = p.add_subparsers(dest="mode", required=True)
    subs.add_parser("source", allow_abbrev=False)
    for mode in ("fit", "audit"):
        cli = subs.add_parser(mode, allow_abbrev=False)
        for key in ("data", "selector", "out"):
            cli.add_argument("--" + key, required=True, type=Path)
        cli.add_argument("--source-sha256", required=True)
        if mode == "audit":
            cli.add_argument("--first", type=Path, required=True)
            cli.add_argument("--repeat", type=Path, required=True)
            cli.add_argument("--fit-sha256", required=True)
    args = p.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "hide accelerators first")
    from copy_calibration import fit

    name = packets.identity(fit)
    expected = fit.digest(name)
    if args.mode == "source":
        print(expected)
        return
    require(args.source_sha256 == expected, "unreviewed code")
    root = fit.source._root(args.data)
    path = args.out
    require(
        path.resolve() == path
        and not path.exists()
        and not path.is_symlink()
        and not path.is_relative_to(root)
        and not path.is_relative_to(packets.ROOT)
        and path.parent.is_dir()
        and path.parent.stat().st_uid == os.geteuid()
        and not path.parent.stat().st_mode & 0o077,
        "new file in owner-only external folder required",
    )
    require(
        args.selector.resolve() == args.selector and args.selector.is_file(),
        "invalid selector path",
    )
    reader = fit.mix.Frozen(args.selector)
    with fit.torch.inference_mode():
        if args.mode == "fit":
            result = trial.learn(root, reader, fit, name)
        else:
            result = trial.evaluate(
                root, reader, fit, name, args.first, args.repeat, args.fit_sha256
            )
    require(
        packets.identity(fit) == name and fit.sha(args.selector) == fit.audit.ARTIFACT,
        "source drift",
    )
    print(args.mode, fit.exclusive(path, result), flush=True)


if __name__ == "__main__":
    main()
