"""Authenticated cycle-four readers, scored on the frozen pre-exposure histories."""

import argparse
import base64
import json
from pathlib import Path
import sys
import numpy as np
import torch

import boundary_snapshot
from cycle_four import model as architecture
from cycle_four_audit import gates
from donor_65 import run as parent
from donor_65.members import require, read, sha
from donor_65.score import read as direct
from source_131 import FIRST, LENGTH, SHORT, STEPS, TARGETS, run as base, observation
from source_131_verify import _read as verify_f2
from source_far.observation import native
from window_gain import digest

HERE = Path(__file__).resolve().parent
ROLES = ("F1", "H1", "H2")
DESIGN = "6a6093f22d779ee06918eea1080f56a03178890d24766e5093cddb579fbebb8f"
ANCHOR = {
    10882: (
        "b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a",
        "0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff",
    ),
    11394: (
        "e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b",
        "b1480525a37c9e003c3aea4c8371187cfbc3407e2ce59aea9253a256a9c48d88",
    ),
}
SHAPE = (2, 3, 2, 2, 256)
# two recipients, short/intact/exchanged, trained/single, pointer live/off, tokens


def compare_single(raw, arm):
    require(
        arm in (*ROLES, "F2")
        and raw.shape == SHAPE
        and raw.dtype == np.float32
        and np.isfinite(raw).all()
        and (raw >= 0).all(),
        "non-finite or unaligned score",
    )
    if arm[1] == "1":
        require(
            raw[:, :, 0].tobytes() == raw[:, :, 1].tobytes(), "one-query control drift"
        )


def encode(i, raw, pages):
    require(
        type(i) is int and 0 <= i < 36 and np.asarray(pages).shape == (2, 3, 8, 2),
        "pair or route geometry",
    )
    return dict(
        index=i,
        nll=base64.b64encode(raw.astype("<f4", copy=False).tobytes()).decode("ascii"),
        ordered=digest(pages),
    )


def decode(record, arm, i, witness):
    require(
        type(record) is dict
        and set(record) == {"index", "nll", "ordered"}
        and type(record["index"]) is int
        and 0 <= record["index"] == i < 36
        and type(record["nll"]) is str
        and gates.is_hash(witness)
        and record["ordered"] == witness,
        "private order, lexical addresses or schema changed",
    )
    raw = np.frombuffer(
        base64.b64decode(record["nll"], validate=True), dtype="<f4"
    ).reshape(SHAPE)
    compare_single(raw, arm)
    return raw


def anchor_pairs(private, step):
    require(type(step) is int and step in STEPS, "unregistered checkpoint")
    pin, seal = ANCHOR[step]
    f2, _ = verify_f2(private, base.HERE / f"evidence/step-{step}.json", pin, seal)
    items, _ = base.snapshot(private, seal, True)
    require(
        f2["binding"] == items[0] and f2["binding"]["step"] == step, "changed F2 header"
    )
    result = []
    for i, row in enumerate(items[1:]):
        losses, _, witness = base.decode(i, row)
        raw = np.stack([losses[:, j : j + 4, :] for j in (0, 4, 11)], axis=1).reshape(
            SHAPE
        )
        compare_single(raw, "F2")
        result.append((witness, raw))
    require(
        len(result) == 36 and digest([x[0] for x in result]) == f2["ordered"],
        "F2 ordering",
    )
    return f2["binding"], result


def check_gate(root, arm, step, boundary, chain):
    require(
        arm in ROLES
        and type(step) is int
        and step in STEPS
        and step < FIRST
        and gates.is_hash(boundary)
        and gates.is_hash(chain),
        "unsupported arm, step or gate",
    )
    snapshot = read(boundary_snapshot.HERE / f"evidence/{arm}-{step}.json", boundary)
    checkpoint = snapshot["checkpoint"]
    require(
        snapshot["reported_gate"] is True
        and snapshot["width"] == base.CAPS[step]
        and snapshot == boundary_snapshot.inspect(root, arm, step, checkpoint),
        "boundary mismatch",
    )
    w = parent.window
    ticket = w.read(w._file(root / "locks" / w.campaign.VERSION, w.TICKET + ".json"))
    require(
        w.commitment(ticket) == w.TICKET
        and ticket["panel"] == w.layout.PANEL
        and ticket["version"] == w.campaign.VERSION,
        "changed round",
    )
    known, _ = w.take(root, arm, step, ticket, checkpoint)
    require(
        known["reported_gate"] is True
        and not known["blocked"]
        and known["checkpoint"] == checkpoint,
        "unpassed development review",
    )
    folder = root / "results" / boundary_snapshot.ident(arm, step, checkpoint)
    prev = None
    for k in (128, 8834, 10882, 11394):
        if k > step:
            break
        item = gates.audit(folder, k, ticket=ticket, expected=w.TICKET, parent=prev)
        require(
            item["through"] == k
            and item["arm"] == arm
            and item["passed"] is (None if k == 128 else True),
            "incomplete gate",
        )
        if k in STEPS:
            g = item["gates"][-1]
            require(
                g["primary"] is True
                and g["step"] == k
                and g["width"] == base.CAPS[k]
                and g["passed"] is True
                and g["probe_131072"] is (True if k == 10882 else None),
                "missing width approval",
            )
        prev = item["chain"]
    require(prev == chain, "wrong terminal gate")
    return checkpoint, folder


@torch.inference_mode()
def score(net, arm, x, audit=False, tail=SHORT):
    """One visible-history predictor per condition. Reuse only a clean prefix."""
    require(
        arm in (*ROLES, "F2")
        and not net.training
        and x.dtype == torch.long
        and x.device.type == "cpu"
        and x.ndim == 2
        and len(x) == 2
        and (x.shape[1], tail) in ((LENGTH, SHORT), (12288, 4096))
        and net.cfg == architecture.preset(arm, "tiny" if tail == 4096 else "200m")
        and ((x >= 0) & (x < net.cfg.text_vocab)).all().item(),
        "wrong matched reader",
    )
    offset = x.size(1) - tail
    chunk = offset - 4096
    values = [[None] * 3 for _ in range(2)]
    routes = [[None] * 3 for _ in range(2)]

    def take(idx, view_id, view, state):
        chosen, live, one = native(net, view, state, audit)
        require(
            chosen.shape == (1, 8, 2)
            and torch.equal(view[:, -TARGETS:], x[idx : idx + 1, -TARGETS:]),
            "changed recipient or routing dimensions",
        )
        if audit and view_id:
            raw = direct(net, view, net.commit(view[:, :-TARGETS]))
            require(
                torch.equal(chosen, raw[0]) and torch.equal(live, raw[1]),
                "prefix reuse drift",
            )
        routes[idx][view_id] = (
            chosen[0] + (offset // 16 if view_id == 0 else 0)
        ).tolist()
        values[idx][view_id] = torch.stack((live, one)).cpu().numpy()

    for idx in range(2):
        view = x[idx : idx + 1, offset:]
        take(idx, 0, view, net.commit(view[:, :-TARGETS]))
    for src in range(2):
        common = net.commit(x[src : src + 1, :chunk])
        for dst in (src, 1 - src):
            view = observation.history(x, src, dst, tail)
            past = net.commit(view[:, chunk:offset], state=common)
            past = net.commit(view[:, offset:-TARGETS], state=past)
            take(dst, 1 + (src ^ dst), view, past)
            del past
        del common
    result = np.asarray(values)
    compare_single(result, arm)
    return result, routes


def recover(
    root, pilot, f2, private, arm, step, boundary, chain, receipt=None, replay=False
):
    require(
        sha(HERE / "DESIGN.md") == DESIGN
        and torch.get_num_threads() == 1
        and torch.get_default_device() == torch.device("cpu"),
        "CPU mode or design",
    )
    expected, folder = check_gate(root, arm, step, boundary, chain)
    source, pairs = anchor_pairs(f2, step)
    ref = base.HERE / f"evidence/f2-{step}.json"
    header, docs, labels, repeats = base.attach(
        root, pilot, step, ref, source["profile"]
    )
    require(source == header, "changed ordered panel or historical implementation")
    spec = dict(
        version="reader-transfer-131-v1",
        design=DESIGN,
        split="training",
        select=False,
        step=step,
        arm=arm,
        seed=42,
        checkpoint=expected,
        boundary=boundary,
        chain=chain,
        source=ANCHOR[step][0],
        parent=ANCHOR[step][1],
        inputs=base.INPUTS,
        code=sha(Path(__file__)),
        reader=header["reader"],
        sources=header["sources"],
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )
    if not replay:
        private.mkdir(mode=0o700, exist_ok=True)
    require(
        private.is_dir()
        and not private.is_symlink()
        and not (private.stat().st_mode & 0o077),
        "private capture only",
    )
    if not replay and not (private / "bind.json").exists():
        require(
            receipt is None and not any(private.iterdir()),
            "uncommitted output directory",
        )
        parent.custody.emit(private / "bind.json", spec)
    objects, h = base.snapshot(private, receipt, replay)
    require(objects[0] == spec, "different experiment")
    rows = [decode(r, arm, i, pairs[i][0]) for i, r in enumerate(objects[1:])]
    if len(rows) < 36:
        require(not replay, "incomplete replay")
        net, ident = parent.load(
            folder / f"step-{step:06d}.pt", expected, base.CAPS[step]
        )
        require(
            (
                ident["cycle"],
                ident["arm"],
                ident["step"],
                ident["seed"],
                ident["checkpoint"],
            )
            == (4, arm, step, 42, expected),
            "unexpected weights",
        )
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            for i in range(len(rows), 36):
                x = torch.from_numpy(
                    np.stack(
                        [np.frombuffer(t, dtype="<u4") for t in docs[2 * i : 2 * i + 2]]
                    ).astype(np.int64)
                )
                raw, pages = score(net, arm, x, audit=i in (0, 3))
                obj = encode(i, raw, pages)
                a = decode(obj, arm, i, pairs[i][0])
                require(raw.tobytes() == a.tobytes(), "wrong typed record")
                file = private / base.FILES[i + 1]
                parent.custody.emit(file, obj)
                require(obj == parent.custody.consume(h, file), "changed record")
                rows.append(a)
                print(
                    f"{i+1} pairs complete receipt={h.hexdigest()}",
                    file=sys.stderr,
                    flush=True,
                )
    require(len(rows) == 36, "incomplete cohort")
    report = dict(
        binding=spec,
        receipt=h.hexdigest(),
        pairs=len(rows),
        targets=18432,
        checked_unsegmented_pairs=2,
        ordered=digest([p for p, v in pairs]),
    )
    return report, np.stack(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private", "f2"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=ROLES, required=True)
    p.add_argument("--step", type=int, choices=STEPS, required=True)
    p.add_argument("--boundary", required=True)
    p.add_argument("--chain", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            recover(**vars(p.parse_args()))[0],
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
