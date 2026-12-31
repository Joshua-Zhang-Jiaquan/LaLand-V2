"""Post-training comparisons of alternative postings, limited to development."""

from pathlib import Path

from data import check, sha
from evaluation.long_context import digest
from one_index import development, lookup, training, reader, text


def fingerprint(files):
    return digest([sha(Path(f)) for f in files])


def header(identity, expected, *, policy, files):
    check(
        identity["arm"] in ("F1", "F2") and identity["step"] == 2048,
        "expected matched development checkpoint",
    )
    info = development.header(identity, expected)
    return dict(
        parent=info,
        policies=policy,
        code=fingerprint(
            (
                __file__,
                lookup.__file__,
                training.__file__,
                reader.__file__,
                text.__file__,
                development.__file__,
                Path(__file__).with_name("DESIGN.md"),
                *files,
            )
        ),
    )
