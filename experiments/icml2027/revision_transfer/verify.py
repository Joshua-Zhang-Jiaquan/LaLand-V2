"""Reconcile frozen revision records, accounting for the original trailing blank line."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).parent
PINS = {
    4096: "31cddb38d392378190ea4a8976702940a740d2fec3fd9887cca0e1285d585378",
    6144: "04ec989d26f0adbebf8d84b0dd1d105a601ff59845655bb6c57158b5ec63fc4d",
    8834: "f1d88a2f3cf25e3696a6a589f24f806ea551d715147d140f3c2cdf6fec59f3c3",
}


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(*, historical=False):
    items = []
    for path in (
        HERE / "__init__.py",
        HERE / "__main__.py",
        HERE / "DESIGN.md",
        HERE.parent / "context_value/__main__.py",
        HERE.parent / "cycle_four/layout.py",
    ):
        raw = path.read_bytes()
        if historical and path.name == "DESIGN.md":
            raw += b"\n"
        items.append(digest(raw))
    return digest(json.dumps(items, separators=(",", ":")).encode())


def check():
    previous = None
    steps = [128, 2048]
    for step, expected in PINS.items():
        raw = (HERE / "evidence" / f"through-{step}.json").read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"frozen evidence changed at {step}")
        current = json.loads(raw)
        if current["source"] != fingerprint(historical=step == 4096):
            raise ValueError(f"analysis files changed at {step}")
        steps.append(step)
        if [m["step"] for m in current["milestones"]] != steps:
            raise ValueError("missing or unordered milestone")
        if previous:
            prefix = dict(current, milestones=current["milestones"][:-1], source=previous["source"])
            if prefix != previous:
                raise ValueError("prior score or identity changed")
        previous = current
    return previous


if __name__ == "__main__":
    check()
    print("All five revision milestones and their source fingerprints agree through 8,834.")
