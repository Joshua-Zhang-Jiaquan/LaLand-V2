"""Authenticate a fixed F2 replay on metadata only. No checkpoints or token arrays loaded."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from continuity import constant, releases, rows
from cycle_four import campaign, model, replay
from cycle_four_audit import gates
from donor_65.members import require, sha, read
from training import train
from window_gain import digest, __main__ as windows
from window_gain.progression import BASE

from . import optimizer as opt

HERE = Path(__file__).parent
RELEASES = (8835, 8963)
ARM = "F2"


def shape(first, step, records):
    packet, begin = opt.indices(step)
    require(packet == first and len(records) == 2048, "different training packet")
    scheduled = records[begin : begin + opt.BATCH]
    batch = train.Batch.from_rows(scheduled, opt.SIZE)
    require(batch.plain == 12 and batch.labels > 0, "wrong global composition")
    count = [bool(r["answers"]) for r in scheduled]
    require(
        all((r["task"] == "plain") == (not bool(r["answers"])) for r in scheduled),
        "wrong role",
    )
    layout = [int(a) + int(b) for a, b in zip(count[:8], count[8:], strict=True)]
    require(sum(layout) == 4, "wrong linked placements")
    return batch, layout


def layout_summary(batches, recipe):
    rows_used = []
    for step in range(opt.START + 1, opt.END + 1):
        packet, begin = opt.indices(step)
        batch, layout = shape(packet, step, batches[packet])
        rows_used.append(
            dict(
                step=step,
                packet=packet,
                begin=begin,
                roles=layout,
                lr=recipe.lr(step, replay.TOKENS[step]),
                denominator=asdict(batch),
                weights=batch.coefficients(recipe),
            )
        )

    def summary(group):
        rank_slots = [x for row in group for x in row["roles"]]
        labels = [row["denominator"]["labels"] for row in group]
        return dict(
            steps=[group[0]["step"], group[-1]["step"]],
            updates=len(group),
            positions=len(group) * opt.POSITIONS,
            plain_labels=len(group) * 12 * opt.SIZE,
            linked_labels=sum(labels),
            linked_range=[min(labels), max(labels)],
            rank_updates_by_linked_rows={str(i): rank_slots.count(i) for i in range(3)},
            single_plain_per_rank=[
                sum(r["roles"][j] == 1 for r in group) for j in range(8)
            ],
            digest=digest(group),
        )

    require(len(rows_used) == 120, "incomplete replay")
    return dict(
        warmup=summary(rows_used[:20]),
        timed=summary(rows_used[20:]),
        transitions=[
            dict(step=r["step"], packet=r["packet"], begin=r["begin"])
            for r in rows_used
            if r["step"] in (8955, 8962, 8963, 9074)
        ],
    )


def packet_lineage(pilot, head):
    packets = releases(pilot)
    known = {"screen": constant("evaluation/diagnose.py", "SCREEN")}
    chosen = {}
    for start, count, path, info in packets:
        if start > RELEASES[-1]:
            break
        h = sha(path / "release.json")
        if start <= opt.START:
            known[path.name] = h
        if start in RELEASES:
            require(
                info["dev"] is None and count == 128 and info["width"] == opt.SIZE,
                "unexpected split, length or cursor",
            )
            chosen[start] = (path, info, h)
    require(
        head["data"] == known
        and head["screen"] == known["screen"]
        and tuple(chosen) == RELEASES,
        "mismatched input lineage",
    )
    return chosen


def pin(root, pilot):
    summary = read(HERE.parent / "window_gain/evidence/windows-8954.json", BASE)
    ticket = gates.read(
        gates._file(root / "locks/iterative-v4", windows.TICKET + ".json")
    )
    require(
        gates.digest(ticket) == windows.TICKET == summary["ticket"],
        "wrong registration",
    )
    expected = summary["readers"][ARM]
    trial, _ = windows.take(root, ARM, opt.START, ticket, expected["checkpoint"])
    require(
        trial == expected
        and not trial["blocked"]
        and trial["profile"]["safe_headroom"],
        "unverified source reader",
    )
    recipe = campaign.Recipe(**campaign.design(ARM, 10882))
    sidecar = gates._file(root / "results" / recipe.id, "step-008954.json")
    meta = gates.read(sidecar)
    require(
        meta["step"] == opt.START
        and meta["sha256"] == expected["checkpoint"]
        and meta["recipe"] == recipe.fixed()
        and meta["config"] == asdict(model.preset(ARM, "200m"))
        and meta["source"] == ticket["source"]
        and meta["release_sha256"] == ticket["release"]
        and meta["inventory"] == train.INVENTORY
        and meta["annotations"] is None
        and meta["seed"] == 42
        and meta["world"] == 8
        and meta["tokens"] == replay.TOKENS[opt.START],
        "unverified resume state",
    )
    paths = packet_lineage(pilot, meta)
    batches = {
        start: list(rows(path, info)) for start, (path, info, _) in paths.items()
    }
    ids = layout_summary(batches, recipe)
    record = dict(
        version="cycle-four-replay-plan-v1",
        split="training",
        seed=42,
        arm=ARM,
        training_profile=BASE,
        binding=windows.TICKET,
        checkpoint=meta["sha256"],
        checkpoint_step=opt.START,
        sidecar=sha(sidecar),
        training_source=meta["source"],
        training_release=meta["release_sha256"],
        packets={str(k): v[2] for k, v in paths.items()},
        schedule=ids,
        implementation=digest(
            [
                sha(Path(x))
                for x in (
                    __file__,
                    opt.__file__,
                    model.__file__,
                    campaign.__file__,
                    replay.__file__,
                    train.__file__,
                    train.Batch.from_rows.__code__.co_filename,
                    windows.__file__,
                    releases.__code__.co_filename,
                )
            ]
        ),
    )
    return record, sidecar.with_suffix(".pt"), meta, recipe, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for arg in ("root", "pilot"):
        parser.add_argument("--" + arg, required=True, type=Path)
    print(
        json.dumps(
            pin(**vars(parser.parse_args()))[0],
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
