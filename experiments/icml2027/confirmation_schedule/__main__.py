"""Only the synthetic census is exposed. No dataset, device or launch arguments."""

import argparse
import json

from .audit import census


def main():
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    print(json.dumps(census(), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
