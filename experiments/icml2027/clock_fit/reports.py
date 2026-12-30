"""Read public timing fields only. Eligibility and clock authentication belong to nomination."""

import math
import os
import re
from pathlib import Path

from crossing_review.observation import _decode, require, sha

from ._rule import BOARD_COUNT, SCREEN

TOKENS = 524288
SECONDS = 3600 / BOARD_COUNT
PARTS = ("ordinary", "evaluation", "save", "final")
TEACHER = "d7cb90fb36202e2e1b3630e8e5b24743d8efc601f0d1cb374673009f12319d62"


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def digest(x):
    return type(x) is str and bool(re.fullmatch("[0-9a-f]{64}", x))


def load(path, expected=None):
    path = Path(os.path.abspath(path))
    require(path.is_file() and path.resolve() == path, "missing or redirected report")
    data = path.read_bytes()
    pin = sha(data)
    require(expected is None or expected == pin, "changed public evidence")
    return _decode(data), pin


def anchors(path, pin):
    if path is None:
        require(pin is None, "missing anchor panel")
        return {}
    require(digest(pin), "anchor digest required")
    data, _ = load(path, pin)
    rows = data["rows"]
    require(
        data["scope"] == "development_step_512"
        and data["matched_cost"] is False
        and data["selection_ready"] is False
        and data["estimates_unit"] == "H100_hours"
        and rows
        and all(re.fullmatch(r"s[0-9]{2}-[a-z0-9-]+-s42", row["name"]) for row in rows)
        and len({row["name"][:3] for row in rows}) == len(rows),
        "expected a unique public development clock panel",
    )
    return {row["name"]: row for row in rows}


def preparation(folder, item, name, pin):
    teacher = item["recipe"]["teacher_sha256"]
    require(type(item["teacher_params"]) is int, "invalid teacher count")
    if name[1:3] not in ("23", "24"):
        require(teacher is None and item["teacher_params"] == 0, "unexpected teacher")
        return 0.0
    evidence, _ = load(folder / "teacher-clock.json", TEACHER)
    require(
        item["teacher_params"] > 0
        and digest(teacher)
        and teacher == evidence["checkpoint"]
        and evidence["includes_student_forward"] is False
        and evidence["student_reports"][name] == pin
        and positive(evidence["teacher_hours"]),
        "unbound teacher cost",
    )
    return evidence["teacher_hours"]


def screen(folder, number, table):
    paths = list(folder.glob(f"s{number:02d}-*-s42.json"))
    require(len(paths) == 1, f"S{number:02d} needs one public screen")
    item, pin = load(paths[0])
    name = paths[0].stem
    recipe = item["recipe"]
    exit_hours = item["trainer_gpu_hours"]
    require(
        re.fullmatch(r"s[0-9]{2}-[a-z0-9-]+-s42", name)
        and item["receipt"]["id"] == recipe["id"] == name
        and item["split"] == "development"
        and item["status"] == "complete"
        and item["step"] == SCREEN
        and item["world"] == BOARD_COUNT
        and item["seed"] == recipe["seed"] == 42
        and item["positions"] == SCREEN * TOKENS
        and digest(item["checkpoint"])
        and positive(exit_hours)
        and recipe["pin_hours"] == [1.0]
        and positive(recipe["pin_hours"][0])
        and recipe["pin_steps"] == [128, 512]
        and len(item["profiles"]) == 1,
        "incompatible development screen",
    )
    # Confirm the one-hour alarm is behind us, even disregarding scoring and I/O.
    last, seconds = 0, 0.0
    for row in item["intervals"]:
        require(
            type(row["first"]) is type(row["last"]) is int
            and row["first"] == last + 1
            and row["first"] <= row["last"]
            and row["positions"] == row["last"] * TOKENS
            and positive(row["train_seconds"]),
            "invalid screen timing intervals",
        )
        last = row["last"]
        seconds += row["train_seconds"]
    require(
        last == SCREEN and 1 < seconds / SECONDS <= exit_hours,
        "unresolved alarm or inconsistent exit",
    )
    data = item["profiles"][0]
    profile, cost = data["profile"], data["cost"]
    speed = profile["training_throughput"]
    require(
        profile["stage"] == 0
        and profile["first"] == 21
        and profile["last"] == 120
        and profile["warmup"] == 20
        and profile["measured"] == 100
        and profile["width"] == cost["width"] == 16384
        and cost["world"] == BOARD_COUNT
        and positive(speed)
        and speed == cost["measured_positions_per_second"]
        and positive(TOKENS / speed / SECONDS),
        "inconsistent training profile",
    )
    prep = preparation(folder, item, name, pin)
    require(not any(key[:3] == name[:3] and key != name for key in table), "wrong anchor identity")
    estimates = None
    if name in table:
        anchor = table[name]
        estimates = anchor["estimates"]
        require(
            anchor["report"] == pin
            and anchor["checkpoint"] == item["checkpoint"]
            and anchor["exit_hours"] == exit_hours
            and anchor["teacher_hours"] == prep
            and digest(anchor["training_sha256"])
            and digest(anchor["costs_sha256"])
            and set(estimates) == set(PARTS)
            and all(type(x) in (float, int) and 0 <= x < exit_hours for x in estimates.values())
            and estimates["ordinary"] > 0
            and estimates["final"] >= estimates["evaluation"],
            "inconsistent public timing anchor",
        )
    return name, dict(
        basis="measured_components" if estimates is not None else "exit_average",
        report_sha256=pin,
        trainer_exit_hours=exit_hours,
        teacher_hours=prep,
        train_positions_per_second=SCREEN * TOKENS / seconds,
        profile_positions_per_second=speed,
        components=estimates,
    )
