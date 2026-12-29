"""Review an offline metadata snapshot. Weight verification requires explicit opt-in."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .compare import compare
from .snapshot import load, verify_metadata, verified_base, verify_hub


def main():
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--metadata", type=Path)
    cli.add_argument("--candidate", type=Path)
    cli.add_argument("--hub", type=Path)
    cli.add_argument("--verify-weights", action="store_true")
    a = cli.parse_args()
    if (a.hub or a.candidate or a.verify_weights) and not a.metadata:
        cli.error("an offline reference directory is required")
    metadata = load() if not a.metadata else verify_metadata(a.metadata)
    report = dict(
        model=metadata["model"],
        revision=metadata["revision"],
        stage="published-digests" if not a.metadata else "offline-metadata",
        authorized=False,
        weight_bytes=metadata["shard_bytes"],
        weight_files_read=False,
    )
    if a.hub:
        verify_hub(a.hub, a.metadata)
    if a.candidate:
        report["tokenizers"] = compare(a.metadata / "tokenizer.json", a.candidate)
    if a.verify_weights:
        report.update(
            stage="local-snapshot", weight_files_read=True, snapshot=verified_base(a.metadata)
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
