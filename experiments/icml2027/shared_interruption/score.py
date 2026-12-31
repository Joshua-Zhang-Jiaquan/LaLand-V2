"""CPU BF16 only. Reuse the exact text scorer with a distinct step-9728 registration."""

import argparse
import json
from pathlib import Path

import torch

from donor_65.members import require, read, sha
from restart_audit import ARMS, STEP, TOKENS, HERE as ARCHIVE, OBSERVED
from restart_audit.cause import REPORT
from shared_text import PANEL, reader_restart as previous, texts
from window_gain import digest

HERE = Path(__file__).resolve().parent
EARLIER = "bb4e3d31d3171dd9be933db13f2591bcdbb461560d5a9410e2c3ac3b826a2edd"


def identity(arm):
    require(arm in ARMS, "unknown reader")
    retained = read(ARCHIVE / "stopped.json", REPORT)
    development = read(
        HERE.parent / "window_gain/evidence/ordinary-9728.json", OBSERVED
    )
    prior = read(HERE.parent / "shared_text/step-8834.json", EARLIER)
    ident = prior["readers"][arm]["identity"]
    checkpoint = retained["reader"][arm]["checkpoint"]
    require(
        prior["step"] == ident["step"] == 8834
        and ident["cycle"] == 4
        and ident["seed"] == 42
        and ident["arm"] == arm
        and prior["split"] == development["split"] == "development"
        and retained["step"] == development["step"] == STEP
        and retained["positions_per_reader"] == development["positions"] == TOKENS
        and retained["ordinary"] == OBSERVED
        and retained["seed"] == 42
        and checkpoint == development["readers"][arm]["checkpoint"]
        and ident["checkpoint"] != checkpoint,
        "unmatched reference, release, or retained panel",
    )
    return dict(ident, step=STEP, positions=TOKENS, checkpoint=checkpoint)


def registration(arm):
    current = identity(arm)
    previous.custody.validate(current, current["checkpoint"], 65536)
    require(torch.get_num_threads() == 1, "expected one CPU thread")
    return dict(
        identity=current,
        parameters=200693283,
        panel=PANEL,
        precision="cpu-bf16",
        engine=str(torch.__version__),
        threads=1,
        code=digest(
            [
                previous.custody.implementation(4),
                *[
                    sha(Path(k))
                    for k in (
                        previous.__file__,
                        previous.scoring.__file__,
                        previous.restart.__file__,
                        texts.__code__.co_filename,
                        __file__,
                        HERE / "DESIGN.md",
                    )
                ],
            ]
        ),
        epoch_receipt=REPORT,
    )


@torch.inference_mode()
def run(pilot, primary, base, arm, private, root=None, receipt=None):
    require(root is not None or receipt, "missing replay receipt")
    config = registration(arm)
    subset = texts(pilot, primary, base)
    if root is None:
        compute = None
    else:
        cursor = config["identity"]
        folder = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
        model, found = previous.load(
            folder / f"step-{STEP:06d}.pt", cursor["checkpoint"], 65536
        )
        require(
            found == cursor
            and model.cfg.decoder == "ar"
            and not model.training
            and sum(p.numel() for p in model.parameters()) == config["parameters"],
            "wrong frozen checkpoint",
        )

        def compute(seq):
            v = previous.scoring.score_suffix(
                model, torch.tensor([seq], dtype=torch.long), head_off=True
            )[0]
            return v["nll"], v["head_off_nll"]

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        rows, pin = previous.recover(private, config, subset, compute, receipt)
    require(
        len(rows) == 16 and (root is not None or receipt == pin), "incomplete report"
    )
    return dict(
        summary=previous.summary(config, rows), receipt=pin, code=config["code"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("pilot", "primary", "base", "private"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--receipt")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
