"""Fixed metadata and receipt checks for synthetic two-query F2 timing."""

from hashlib import sha256
from pathlib import Path

import aligned_span
import boundary_snapshot as boundaries
from restart_audit import check, digest, file_hash
from width_checks import _parse

HERE = Path(__file__).resolve().parent
STEP, WIDTH, PREFIX = 11650, 262144, 261888
CONFIG = {"S": (3840, 2), "L": (PREFIX, 2)}
# Warmup followed by four paired measurements.
ORDERS = ("SL", "SL", "LS", "LS", "SL")
INPUTS = dict(
    repeat="2bf83261bf5ac8577d472ad2666e8e8e437e32f40cac21ea7522c34c06d64828",
    clean="5e3288f36e19f193fe488afc759e74a3c6e6b53d6b4636637c52ba24de4a8a7c",
)
DESIGN = "4be82b63d4f27f54c42e872017bee5ba74f41b74fb9b2e511f9628dc9f63ebf6"
TICKET = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"
HEADER = dict(
    version="short-time-262-v1", split="generated", device="cpu", precision="BF16",
    seed=42, arm="F2", cycle=4, step=STEP, positions=8926258176, width=WIDTH,
    threads=1, batch=1, design=DESIGN, inputs=INPUTS, registration=TICKET,
)


def files():
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed protocol")
    extra = (
        "short_time_262/__init__.py short_time_262/run.py short_time_262/session.py "
        "short_time_262/verify.py historical_reader/__init__.py historical_reader/files.json "
        "source_262/eligibility.py short_reader_262/neural.py boundary_snapshot/__init__.py "
        "cycle_four_audit/gates.py shared_stages/capture.py window_gain/__main__.py "
        "within_width/analysis.py fixed_131/__main__.py distant_sums/custody.py "
        "donor_65/members.py short_reader_262/DESIGN.md width_checks/__init__.py "
        "cycle_four/campaign.py confirmation/stages.py evaluation/development.py"
    ).split()
    return aligned_span.files() | {name: file_hash(HERE.parent / name) for name in extra}


def read(path, pin):
    """Decode only witnessed bytes, rejecting duplicate keys and nonfinite numbers."""
    before = boundaries.signature(path)
    raw = path.read_bytes()
    check(boundaries.signature(path) == before and sha256(raw).hexdigest() == pin,
          "unverified archive")
    return _parse(raw)


def admission(checkpoint, boundary, chain):
    """Check caller commitments against the published boundary, also on offline replay."""
    pins = [checkpoint, boundary, chain]
    check(all(map(boundaries.pin, pins)) and len(set(pins)) == 3, "distinct SHA-256 pins required")
    row = read(boundaries.HERE / "evidence" / "F2-11650.json", boundary)
    side = row["sidecars"]
    check(
        row["version"] == "cycle-four-checkpoint-v1" and row["protocol"] == boundaries.PROTOCOL
        and row["reported_gate"] is True and row["previous"] == 11514
        and row["checkpoint"] == checkpoint and row["previous_checkpoint"] != checkpoint
        and boundaries.pin(row["previous_checkpoint"])
        and all(row[k] == HEADER[k] for k in ("arm", "seed", "step", "positions", "width"))
        and row["positions"] == boundaries.positions(STEP)
        and set(side) == {"previous", "current", "development", "extra", "profile", "replay"}
        and all(map(boundaries.pin, side.values())) and len(set([*pins, *side.values()])) == 9,
        "unverified 262K endpoint or missing 131K probe",
    )
    return dict(checkpoint=checkpoint, boundary=boundary, chain=chain,
                primary=side["development"], probe_131072=side["extra"])
