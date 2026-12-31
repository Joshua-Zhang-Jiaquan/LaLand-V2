"""Read only the two precommitted ordinary training rows and retain no raw output."""

from argparse import ArgumentParser
import json
from pathlib import Path
import struct

from continuity import releases
from donor_65.members import read, require, sha
from source_65.inputs import fingerprint
from source_65.roster import digest
from .roster import FIRST, HERE, KEEP, SHORT, TARGETS, inventory

ROSTER = "fb088ec0d97618d298d6143927d3ad6a2fe4b7a05387af04622338a5264c166b"


def member(path, info, c):
    token_file = path / "tokens.u32"
    require(
        c.start >= FIRST and info["dev"] is None
        and info["width"] == c.width == 524288 and 0 <= c.row < info["count"]
        and info["tokens"] == c.token_file
        and 0 <= c.end - c.length < c.end <= c.width
        and token_file.is_file() and not token_file.is_symlink()
        and token_file.stat().st_size == 4 * info["positions"],
        "invalid training file or bounds",
    )
    with token_file.open("rb") as f:
        f.seek(4 * c.width * c.row)
        full = f.read(4 * c.width)
    require(len(full) == 4 * c.width and fingerprint(full) == c.row_hash, "wrong row")
    raw = full[4 * (c.end - c.length) : 4 * c.end]
    require(
        len(raw) == 4 * c.length and max(t for t, in struct.iter_unpack("<I", raw)) < 248070,
        "invalid member or vocabulary",
    )
    return raw


def extract(raw, length, offset):
    end = len(raw) - 4 * offset * TARGETS
    begin = end - 4 * length
    require(
        len(raw) % 4 == 0 and type(offset) is int and type(length) is int
        and offset >= 0 and length > KEEP and length % 256 == 0
        and 0 <= begin < end <= len(raw),
        "invalid window",
    )
    return raw[begin:end]


def histories(a, b):
    require(len(a) == len(b) and len(a) % 1024 == 0 and len(a) > 4 * KEEP, "bad pair")
    n = len(a) - 4 * KEEP
    return a[-4 * SHORT :], a, b[:n] + a[n:]


def select(pilot):
    result, sites = inventory(pilot)
    require(
        result == read(HERE / "roster.json", ROSTER)
        and result["eligible"] and result["eligible_for_selection"] is False,
        "no permitted two-source design",
    )
    w = result["windows"]
    files = {start: (p, meta) for start, _, p, meta in releases(pilot) if start >= FIRST}
    sources = [member(*files[s.start], s) for s in sites]
    views, commits = [], []
    for j in w["offsets"]:
        a, b = (extract(raw, w["full"], j) for raw in sources)
        pair = []
        for original, donor in ((a, b), (b, a)):
            short, full, swap = histories(original, donor)
            cut = 4 * w["exchange"]
            require(
                len(full) == len(swap) == 4 * w["full"]
                and full[cut:] == swap[cut:] and full[:cut] != swap[:cut]
                and short == full[-4 * SHORT :] == swap[-4 * SHORT :]
                and len(full[cut:]) == 4 * KEEP,
                "wrong exchange",
            )
            pair.append((short, full, swap))
            commits.append([fingerprint(x) for x in (short, full, swap, full[-4 * TARGETS :])])
        views.append(tuple(pair))
    require(
        len(commits) * TARGETS == result["target_count"]
        and all(len(set(col)) == len(commits) for col in zip(*commits, strict=True)),
        "nonunique windows or targets",
    )
    report = dict(
        version="two-training-sources-inputs-v1",
        roster=ROSTER,
        code=sha(Path(__file__)),
        split="training",
        eligible_for_selection=False,
        cross_domain=result["cross_domain"],
        parents=len(sources),
        windows_per_parent=len(views),
        full=w["full"],
        short=SHORT,
        exchanged=w["exchange"],
        min_distance=w["full"] - TARGETS - w["exchange"] + 1,
        target_count=len(commits) * TARGETS,
        ordered=digest(commits),
    )
    return report, views


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", required=True, type=Path)
    print(json.dumps(select(p.parse_args().pilot)[0], sort_keys=True, allow_nan=False, indent=2))
