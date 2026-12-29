"""Read-only catalog check. The CLI has no data or submission options."""

import argparse
import json

from .protocol import catalog


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(catalog(), sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
