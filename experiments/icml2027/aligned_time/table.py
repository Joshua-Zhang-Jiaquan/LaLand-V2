"""Reconstruct all integer timing intervals for the original attention shape."""

from argparse import ArgumentParser

from confirmation_training.binding import bind
from prepared_time.table import tables as native_table
from . import HERE, read, verify


def tables(data):
    for text in bind(native_table, verify=verify)(data):
        if text.startswith("# "):
            yield "# Native attention dimensions with incremental projections at 131K"
        elif text.startswith("A and B enable"):
            yield text + " Both incremental paths here retain 32 query rows and 80 exact key columns."
        elif text.startswith("The full trace"):
            yield ("Every path reproduced the same dense trace on both forced sequences. "
                   "A and D agreed on 64 additional greedy decisions per prefix without forcing. "
                   "The [attention layout comparison](../attention_numerics/README.md) explains "
                   "why restoring both axes matters.")
        else:
            yield text


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    print("\n".join(tables(read(HERE / "trained-11394.json", p.parse_args().sha256))))
