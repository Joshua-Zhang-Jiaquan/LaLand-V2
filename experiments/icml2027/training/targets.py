"""Training-only page annotations and frozen hidden-state targets.

No label is attached to the clean prefix input or to a development call.
"""

import json
from dataclasses import asdict

import numpy as np
import torch
from data import check, read, sha
from model import Config, LaLaLanD

from .config import INVENTORY, LINKS, LONG_DEV


def screen_tags(root):
    path = root.parent / "hl-next16/raw/links.jsonl"
    check(sha(path) == LINKS, "screen annotations changed")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    tags = {r["slot"]: r for r in records}
    check(len(records) == len(tags) == 1024, "invalid screen links")
    return tags


def evidence(rows, width, tags):
    """Build only a microbatch. Page addresses are absolute, even on streamed input."""
    check(width > 0 and width % 32 == 0, "invalid evidence length")
    target = np.full((len(rows), width // 32, 2), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        task = r["task"]
        if task == "plain":
            check(not r["answers"] and not r.get("annotations"), "plain evidence")
            continue
        check(task in ("span", "math", "related", "update"), "unexpected task")
        screen = "slot" in r
        if screen:
            tag = tags[r["slot"]]
            check(tag["task"] == task, "wrong screen annotation")
            links = tag["links"]
        else:
            links = r["annotations"]
        shift = 9 if screen else 0
        check(len(links) == len(r["answers"]) > 0, "answer count")
        for (a, b), link in zip(r["answers"], links, strict=True):
            q = link["query_start"] - shift
            pages = link["evidence"]
            check(
                [a + shift, b + shift] == list(link["answer"])
                and a % 32 == 0
                and 0 <= q < a < b <= min(width, a + 32),
                "misaligned evidence",
            )
            check(
                len(pages) == (1 if task == "span" else 2)
                and all(p >= 0 and p % 16 == 0 and p + 16 <= q for p in pages)
                and pages == sorted(set(pages)),
                "non-prefix evidence",
            )
            # First entry on an update contains the deliberately stale answer.
            labels = pages[-1:] if task == "update" else pages
            check(target[i, a // 32, 0] < 0, "duplicate answer block")
            target[i, a // 32, : len(labels)] = [p // 16 for p in labels]
    return torch.from_numpy(target)


def load_teacher(path, recipe, student, device):
    """Only an explicitly pinned checkpoint produced from the same training release."""
    if recipe.teacher_sha256 is None:
        check(path is None, "unexpected teacher path")
        return None
    check(path is not None and path.is_file(), "teacher file missing")
    receipt = read(path.with_suffix(".json"))
    check(sha(path) == receipt.pop("sha256") == recipe.teacher_sha256, "wrong teacher digest")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    check(
        checkpoint["meta"] == receipt
        and receipt["inventory"] == INVENTORY
        and receipt["long_dev"] == LONG_DEV,
        "wrong teacher run",
    )
    kind = receipt["recipe"]["model"]
    with torch.random.fork_rng(devices=[]):
        if kind == "legacy_b":
            teacher = LaLaLanD(Config(**receipt["config"]))
        else:
            check(kind == "research", "unknown teacher type")
            from architecture import ModelConfig, build_model

            teacher = build_model(ModelConfig(**receipt["config"]))
    effective = asdict(teacher.cfg)
    # Prior research teachers predate this optional head. Only the disabled
    # default can be reconstructed from such a receipt, with strict weight loading.
    if (
        kind == "research"
        and "copy_dim" not in receipt["config"]
        and effective.get("copy_dim") == 0
    ):
        effective.pop("copy_dim")
    check(effective == receipt["config"], "teacher config")
    check(
        teacher.cfg.d_model == (student.cfg.teacher_dim or student.cfg.d_model)
        and teacher.cfg.text_vocab == student.cfg.text_vocab
        and teacher.cfg.mask_id == student.cfg.mask_id,
        "teacher/student mismatch",
    )
    teacher.load_state_dict(checkpoint["model"], strict=True, assign=True)
    return teacher.to(device=device).eval().requires_grad_(False)


class Targets:
    def __init__(self, cfg, teacher, root):
        self.teacher = teacher
        self.labels = cfg.supervision in ("both", "evidence")
        self.tags = screen_tags(root) if self.labels else {}
        check((cfg.refinement == "diffusion") == (teacher is not None), "teacher setting")

    @torch.no_grad()
    def __call__(self, bundle, indices, rows, seeds):
        x = rows[0]
        opts = {"seeds": seeds}
        if self.labels:
            labels = evidence([bundle.rows[j] for j in indices], x.size(1), self.tags)
            opts["evidence"] = labels.to(x.device)
        if self.teacher is not None:
            from architecture import extract_teacher

            with torch.autocast(
                x.device.type, dtype=torch.bfloat16, cache_enabled=False, enabled=x.is_cuda
            ):
                hidden = extract_teacher(self.teacher, x)
            check(
                hidden.shape == (*x.shape, self.teacher.cfg.d_model) and not hidden.requires_grad,
                "invalid teacher output",
            )
            opts["teacher"] = hidden
        return opts
