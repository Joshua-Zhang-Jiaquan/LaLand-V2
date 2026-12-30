"""Print the four public scenario comparisons. Never request an allocation."""

from . import encode, report

if __name__ == "__main__":
    print(encode(report()), end="")
