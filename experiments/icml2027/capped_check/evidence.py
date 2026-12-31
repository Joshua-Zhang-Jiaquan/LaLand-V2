"""Authenticate pair files and reconstruct controls without prompts or model code."""

import base64
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .numbers import compare, decide, recompute, require

ROOT = Path(__file__).resolve().parent.parent
DONOR = "f4bd025d5ae253bae7865ed415253c062ec1fbdc2a85d9a9c22b16be4605e826"
SHORT = "5e6e47ba3a7d2dc0f0ce259c0db7a85e66eb216cb4a27a8b188e75fe4d8811fa"
LONG = "29da50be583b7d8ac2755b1ed0eaf23e61d865669a6d0433c393f2424cdca9de"
FILES = ["bind.json"] + [f"pair-{q:02d}.json" for q in range(20)]


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def content(path):
    require(path.is_file() and not path.is_symlink(), "missing or redirected input")
    return path.read_bytes()


def controls():
    reports = []
    for source, pin in (
        ("donor_65/evidence", DONOR),
        ("pointer_posterior/crop", SHORT),
        ("pointer_posterior/long", LONG),
    ):
        raw = content(ROOT / source / "f2-8954.json")
        require(sha256(raw).hexdigest() == pin, "changed published control")
        reports.append(json.loads(raw))
    return reports


def binding(reports):
    donor, crop, long = [r["binding"] for r in reports]
    require(
        crop["parent"] == LONG and long["prior"] == DONOR
        and donor["checkpoint"] == crop["model"] == long["model"],
        "unmatched control lineage",
    )
    paths = [
        "capped_memory/" + p for p in
        ("DESIGN.md", "run.py", "state.py", "check.py", "reader.py", "forward.py", "stats.py")
    ] + [
        "pointer_posterior/long/run.py", "pointer_posterior/crop/audit.py",
        "cued_gate/reader.py", "read_horizon/state.py", "remote_cues/intervention.py",
    ]
    return dict(
        version="capped-16-segments-v1",
        dependencies=digest([sha256(content(ROOT / p)).hexdigest() for p in paths]),
        inputs=[SHORT, LONG], parent=DONOR, routes=long["ordered_routes"],
        seed=42, split="development", step=8954, arm="F2", model=long["model"],
        precision="cpu-bf16-fp32", alpha=16384 / 49152,
    )


def read_pairs(folder, header, receipt):
    require(folder.is_dir() and not folder.is_symlink(), "wrong archive")
    require({p.name for p in folder.glob("*.json")} == set(FILES), "incomplete pair archive")
    manifest = sha256()
    data = []
    for name in FILES:
        raw = content(folder / name)
        manifest.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())
        data.append(json.loads(raw))
    require(manifest.hexdigest() == receipt and data[0] == header, "archive commitment mismatch")
    return data[1:]


def matrix(records, dtype, shape, *, cap=False):
    key, field = ("index", "data") if cap else ("ordinal", "payload")
    values = []
    for i, record in enumerate(records):
        require(type(record[key]) is int and record[key] == i, "wrong pair order")
        raw = base64.b64decode(record[field], validate=True)
        values.append(np.frombuffer(raw, dtype).reshape(shape))
    matrix = np.stack(values)
    require(len(matrix) == 20 and np.isfinite(matrix).all() and matrix.min() >= -1e-10,
            "invalid archived scores")
    return matrix


def match(x, donor, wide, changed):
    """Compare all 256 deployed scores, covering both pointer modes and histories."""
    require(np.array_equal(wide[:, 0, 6:], wide[:, 1, 6:]), "4K control changed on exchange")
    for world, start in enumerate((3, 8)):
        native, cue = (x[:, world, i] for i in (0, 1))
        observed = wide[:, world]
        require(
            np.array_equal(native[:, 0], donor[:, start:start + 2])
            and np.array_equal(native[:, 0, 0], observed[:, 5])
            and np.array_equal(cue[:, 0], observed[:, 2:4])
            and np.array_equal(observed[:, 7], donor[:, 0]),
            "deployed controls or pointer order changed",
        )
        # A switch is shared by the two modes and all 32 tokens. Equal
        # scores can hide switches, so bound rather than infer the exact mask.
        local = donor[:, start + 2:start + 4]
        possible = (cue[:, 0] == local).reshape(40, 2, 8, 32).all((1, 3))
        necessary = (native != cue).reshape(40, 6, 8, 32).any((1, 3))
        require(
            not (necessary & ~possible).any()
            and (necessary.sum(1) <= changed[:, world]).all()
            and (changed[:, world] <= possible.sum(1)).all(),
            "incompatible block routing",
        )


def diagnostics(pairs):
    refs = []
    for i, pair in enumerate(pairs):
        require(len(pair["checks"]) == 4, "incomplete reciprocal checks")
        for check in pair["checks"]:
            require(len(check["checked"]) == 2, "missing policy")
            for policy in check["checked"]:
                require(len(policy) == 3, "missing background")
                for result in policy:
                    require(result["calls"] == 1, "wrong partition count")
                    if i not in (0, 10):
                        require(set(result) == {"calls"}, "unexpected reference")
                        continue
                    r = result["reference"]
                    require(
                        result["mutated"] is True and 0 <= r["count_error"] < 2
                        and 0 <= r["peak"] < 1e6
                        and all(0 <= r["normalized"][k] < 4.00001e-5 for k in ("mass", "values")),
                        "failed recorded numerical check",
                    )
                    refs.append(r)
    require(len(refs) == 48, "wrong numerical audit coverage")
    return dict(
        sequences=80, forward_interventions=480, reference_and_mutation=48,
        max_abs=max(v["peak"] for v in refs),
        max_count_error=max(v["count_error"] for v in refs),
        max_relative={k: max(v["normalized"][k] for v in refs) for k in ("mass", "values")},
    )


def verify(summary, private, receipt, archive, short, long):
    result = json.loads(content(summary))
    controls_public = controls()
    expected = binding(controls_public)
    require(receipt == result["receipt"] and result["binding"] == expected, "wrong cap study")
    caps = read_pairs(private, expected, receipt)
    donor, crop, full = [
        read_pairs(path, report["binding"], report["receipt"])
        for path, report in zip((archive, short, long), controls_public, strict=True)
    ]
    audit = diagnostics(caps)
    for records, report, size in ((crop, controls_public[1], 2), (full, controls_public[2], 4)):
        require(all(len(r["audits"]) == size for r in records), "missing prior routes")
        routes = [a["routing"] for r in records for a in r["audits"]]
        require(digest(routes) == report["binding"]["ordered_routes"], "control routes changed")
        if size == 4:
            require(routes == [a["route"] for r in caps for a in r["checks"]], "cap routes changed")
    changed = np.array([a["changed"] for r in full for a in r["audits"]]).reshape(40, 2)
    d = matrix(donor, "<f4", (2, 13, 256))
    c = matrix(crop, "<f8", (2, 6, 256))
    w = matrix(full, "<f8", (2, 2, 8, 256))
    x = matrix(caps, "<f4", (2, 2, 2, 3, 2, 256), cap=True)
    match(x.reshape(40, 2, 2, 3, 2, 256), d.reshape(40, 13, 256),
          w.reshape(40, 2, 8, 256), changed)
    # Channels 5 and 2 are the deployed 16K native and cue NLLs. The
    # probability-normalized controls in 4 and 0 are different estimands.
    estimates = recompute(x, c[:, :, [5, 2]], d[:, :, 0])
    compare(dict(binding=expected, receipt=receipt, audit=audit, **estimates), result)
    compare(decide(result["scores"]["cue_live"]), result["decision"])
