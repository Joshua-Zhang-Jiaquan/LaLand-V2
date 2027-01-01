"""Check generated D2 replay locally and print one aggregate JSON document."""

from argparse import ArgumentParser
import sys

from . import launch


if __name__ == "__main__":
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    sys.stdout.buffer.write(launch())
