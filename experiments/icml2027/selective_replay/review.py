"""Standard library replay audit, independent integer operation counts and storage summary."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import re
import sys

from row_replay import review as base
from . import frontier


IDENTITY = "48b9772f14c55fa74b74ba290b983cc987ab5ac03a6b8762493acf3a0b52ad9b"
RECEIPT = "43338cb5e7eb2419544ad54b2a4f573b67f9398a8a53c92465467a3c1a447f31"
HERE = Path(__file__).resolve().parent
NAMES = ("native", "cast", "ce2", "layer1", "local", "head", "body", "both")
DECODERS = ("diffusion", "ar")
SMALL = tuple(product(DECODERS, (4, 2)))
LARGE = tuple(product(DECODERS, NAMES))
require = base.require
encode = base.canonical


def predicted(decoder, schedule, tiny):
    """Count products skipped when the last linear operator's inputs can be retained."""
    require(decoder in DECODERS and schedule in NAMES and type(tiny) is bool, "wrong schedule")
    if tiny:
        d, h, dh, ff, embed, vocab, layers, enc = (32, 16, 8, 64, 16, 96, 4, 2)
        active = 1942 if decoder == "diffusion" else 3104
        # Per-segment min(active,26) on the generated 16-row fixture.
        two = 1233 if decoder == "diffusion" else 1280
    else:
        d, h, dh, ff, embed, vocab, layers, enc = (1536, 256, 64, 4096, 512, 248070, 36, 20)
        active = 2048 if decoder == "diffusion" else 4096
        two = 512
    if decoder == "ar":
        enc = 0
    positions = 4096
    # QKV, attention output and gate/up. Checkpoint replay stops before down.
    shared = d * (2 * d + 2 * h + 2 * ff) + 2 * d * (dh + 1)
    encoder = 2 * positions * (shared + 2 * 32 * d + 2 * h * (dh + 1))
    decoder_layer = 2 * positions * (shared + 2 * 80 * d)
    kept = layers if schedule in ("body", "both") else int(schedule in ("layer1", "local"))
    ce = active if schedule in ("head", "both") else two if schedule in ("ce2", "local") else 0
    layer_cost = min(kept, enc) * encoder + max(0, kept - enc) * decoder_layer
    head_cost = 2 * ce * embed * (d + vocab)
    return dict(
        kept=kept, ce=ce, layer_cost=layer_cost, head_cost=head_cost, total=layer_cost + head_cost
    )


def audit_small(row, index):
    decoder, group = SMALL[index]
    base.fields(
        row,
        (
            "decoder",
            "group",
            "copy_dim",
            "precision",
            "initial",
            "inputs_sha256",
            "reference_pages",
            "cells",
        ),
    )
    require(
        (row["decoder"], row["group"], row["copy_dim"], row["precision"])
        == (decoder, group, 64, "bf16")
        and type(row["group"]) is type(row["copy_dim"]) is int,
        "wrong generated grid",
    )
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", row[k])
            for k in ("initial", "inputs_sha256", "reference_pages")
        ),
        "bad fingerprints",
    )
    cells = row["cells"]
    base.fields(cells, NAMES)
    ref = cells["native"]
    forward, backward = ref["work"]["forward"], ref["work"]["backward"]
    for name, item in cells.items():
        without = {k: v for k, v in item.items() if k != "leases"}
        arm = "serial_nested" if name == "native" else "serial_reduced"
        base.audit_arm(arm, without, ref, decoder)
        require(item["work"]["forward"] == forward, "changed forward")
        w = item["work"]["backward"]
        expected = predicted(decoder, name, True)
        require(
            backward["ce_positions"] - w["ce_positions"] == expected["ce"]
            and backward["matrix_flops"] - w["matrix_flops"] == expected["total"],
            "tiny work discrepancy",
        )
        counts = item["leases"]
        if name == "native":
            require(counts == {}, "unexpected cast reuse")
        else:
            require(
                counts
                == dict(
                    backward=16,
                    bytes=16 * 2 * 96 * 16,
                    casts=16,
                    forward=forward["ce_entries"],
                    replay=w["ce_entries"],
                    projections=w["ce_positions"] + forward["ce_positions"],
                )
                and all(type(v) is int for v in counts.values()),
                "different cast count",
            )


def audit_large(rows):
    base.fields(rows, DECODERS)
    for decoder in DECODERS:
        group = rows[decoder]
        base.fields(group, NAMES)
        ref = group["native"]
        chunks = 8 if decoder == "diffusion" else 16
        for name, r in group.items():
            integers = set(
                (
                    "active_targets backward_matrix_flops chunks dispatch_events forward_casts "
                    "forward_matrix_flops forward_peak_bytes gradient_bucket_and_moments_bytes "
                    "group initial_bytes matrix_flops nonzero_calls parameters planned_retained_chunks "
                    "planned_retained_layers positions replay_casts sampled_peak_bytes segment "
                    "storage_samples stream_ce trainable_parameters"
                ).split()
            )
            labels = {"forward_peak_operator", "sampled_peak_operator"}
            tiles = {"forward_projection_tiles", "replay_projection_tiles"}
            base.fields(
                r,
                integers
                | labels
                | tiles
                | {"size", "decoder", "schedule", "outer_checkpoint", "synthetic", "substitutions"},
            )
            require(
                all(type(r[k]) is int and r[k] >= 0 for k in integers)
                and all(type(r[k]) is str and 0 < len(r[k]) <= 100 for k in labels)
                and all(type(r[k]) is list and all(type(x) is int for x in r[k]) for k in tiles)
                and r["substitutions"]
                == ["active CE nonzero count", "lexical alignment and ID range truth values"],
                "wrong metadata types or substitutions",
            )
            require(
                r["decoder"] == decoder
                and r["schedule"] == name
                and r["size"] == "1b"
                and r["synthetic"] is True
                and r["outer_checkpoint"] is False
                and r["group"] == 16
                and r["positions"] == r["segment"] == 4096
                and r["chunks"] == chunks
                and r["active_targets"] == chunks * 256
                and r["stream_ce"] == 256,
                "different metadata grid",
            )
            # Lexical selection freezes q and k. AR also freezes four timestep embeddings.
            frozen = 2 * 1536 * 128 + (4 * 1536 if decoder == "ar" else 0)
            require(
                r["parameters"] == 1013403681
                and r["trainable_parameters"] == r["parameters"] - frozen
                and r["gradient_bucket_and_moments_bytes"] == 12 * r["trainable_parameters"]
                and r["initial_bytes"] == 4 * r["parameters"] + 12 * r["trainable_parameters"]
                and r["initial_bytes"] <= r["forward_peak_bytes"] <= r["sampled_peak_bytes"]
                and 0 < r["storage_samples"] <= r["dispatch_events"]
                and r["nonzero_calls"] == 2,
                "storage or coverage mismatch",
            )
            expected = predicted(decoder, name, False)
            require(
                r["forward_projection_tiles"] == [256] * chunks
                and r["replay_projection_tiles"] == [256] * (2 * chunks - expected["ce"] // 256)
                and r["planned_retained_chunks"] * 256 == expected["ce"]
                and r["planned_retained_layers"] == expected["kept"]
                and r["forward_casts"] == (chunks if name == "native" else 1)
                and r["replay_casts"] == (2 * chunks if name == "native" else 0),
                "tile or cast count",
            )
            require(
                r["matrix_flops"] == r["forward_matrix_flops"] + r["backward_matrix_flops"]
                and ref["matrix_flops"] - r["matrix_flops"] == expected["total"],
                "projected work discrepancy",
            )
        frontier.compare(group)


def verify(receipt):
    base.fields(receipt, ("source", "numerical", "metadata"))
    s = receipt["source"]
    require(
        sha256(encode(s)).hexdigest() == IDENTITY
        and s["generated"] is True
        and s["hardware_qualified"] is False
        and s["apply_to_trainer"] is False
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == s["design"],
        "different measured source",
    )
    small = receipt["numerical"]
    require(type(small) is list and len(small) == 4, "small grid")
    for i, row in enumerate(small):
        audit_small(row, i)
        for k in ("initial", "inputs_sha256", "reference_pages"):
            require(row[k] == small[i // 2 * 2][k], "group-dependent input or pages")
    audit_large(receipt["metadata"])
    return receipt


def archive(root):
    require(
        root.is_dir()
        and not root.is_symlink()
        and {f.name for f in root.iterdir()} == {f"{i}.json" for i in range(20)},
        "incomplete independent run",
    )
    source = None
    small = []
    large = {d: {} for d in DECODERS}
    for i in range(20):
        path = root / f"{i}.json"
        require(
            path.is_file() and not path.is_symlink() and 0 < path.stat().st_size < 50000,
            "unsafe file",
        )
        raw = path.read_bytes()
        row = json.loads(raw)
        base.fields(row, ("source", "setting", "result", "kind"))
        if i == 0:
            source = row["source"]
        require(
            row["source"] == source
            and type(row["setting"]) is int
            and row["setting"] == i
            and row["kind"] == ("tiny" if i < 4 else "metadata")
            and encode(row) == raw,
            "different worker or setting",
        )
        if i < 4:
            small.append(row["result"])
        else:
            d, name = LARGE[i - 4]
            large[d][name] = row["result"]
    return verify(dict(source=source, numerical=small, metadata=large))


def paired(left, right):
    a = archive(left)
    b = archive(right)
    require(
        all(not (left / f"{i}.json").samefile(right / f"{i}.json") for i in range(20)),
        "two separate runs required",
    )
    require(encode(a) == encode(b), "different outputs")
    return a


def load():
    raw = (HERE / "evidence.json").read_bytes()
    require(sha256(raw).hexdigest() == RECEIPT, "incorrect evidence bytes")
    receipt = verify(json.loads(raw))
    require(encode(receipt) == raw, "evidence format")
    return receipt


def report(receipt):
    verify(receipt)
    exact = {
        f"{r['decoder']}_{r['group']}": {name: r["cells"][name]["identical"] for name in NAMES}
        for r in receipt["numerical"]
    }
    return dict(
        exact=exact, metadata={d: frontier.compare(row) for d, row in receipt["metadata"].items()}
    )


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pair", nargs=2, type=Path)
    args = parser.parse_args()
    value = paired(*args.pair) if args.pair else report(load())
    sys.stdout.buffer.write(encode(value))
