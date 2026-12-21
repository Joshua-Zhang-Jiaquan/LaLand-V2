"""Run parameter, forward/backward and stream capacity checks without downloading data."""

import argparse

import torch

from .config import recipe
from .evaluate import finite
from .model import LaLand, Stream


def counts(size):
    config = recipe(size)
    with torch.device("meta"):
        m = LaLand(config)
    values = {k: sum(p.numel() for p in module.parameters()) for k, module in m.named_children()}
    values["backbone_tied"] = values.pop("backbone")
    values["total"] = sum(values.values())
    if size == "1b" and values != config["parameters"]:
        raise ValueError(values)
    return values


def smoke(size, device):
    config = recipe(size)
    model = LaLand(config).to(device)
    x = torch.randint(config["backbone"]["vocab"], (1, 32), device=device)
    s = Stream()
    with torch.autocast(device.type, dtype=torch.bfloat16):
        model.commit(x, s)
        logits = model.logits(model.sample(model.condition(s)))
        loss = torch.nn.functional.cross_entropy(logits[0], x[0, -16:])
    loss.backward()
    if not torch.isfinite(loss) or not all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    ):
        raise FloatingPointError("Nonfinite smoke check")
    print("Random-input BF16 forward and backward passed", size, list(logits.shape))


@torch.inference_mode()
def capacity(device):
    c = recipe("tiny")
    for k in (
        "archive_pages",
        "recent_capacity",
        "recent_retained_min_when_full",
        "archive_top_pages",
    ):
        c["history"][k] = recipe()["history"][k]
    model = LaLand(c).eval().to(device)
    s = model.prefill(torch.randint(512, (1, 1048576), device=device), chunk=4096)
    h = s.history
    assert finite(s) and h.total_pages == 8188 and h.recent.size(1) == 32
    assert model.condition(s).selected.size(1) == 8
    model.prefill(torch.randint(512, (1, 640), device=device), s)
    assert h.page_index(0) is None and h.page_index(128) == 0 and h.keys.size(1) == 8192
    print("Passed 1,048,576 tokens and FIFO rollover at reduced width")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", choices=["tiny", "pilot", "1b"])
    cli.add_argument("--capacity", action="store_true")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4 if args.smoke == "1b" else 1)
    print(counts("1b"))
    if args.smoke:
        smoke(args.smoke, torch.device(args.device))
    if args.capacity:
        capacity(torch.device(args.device))
