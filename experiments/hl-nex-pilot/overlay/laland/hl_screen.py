"""Disposable timing trials, never eligible for release or continuation."""
import argparse
import torch.distributed as dist
from .hl_train import options, run_steps


def main():
    a = options(argparse.ArgumentParser()).parse_args()
    start = {"low": 0, "iterative": 954}[a.variant]
    if (a.steps != start + 12 or a.size != "pilot" or a.resume or a.parent
        or a.fixture or a.dry_run or bool(a.foundation) != bool(start)):
        raise ValueError("Invalid screen")
    try:
        run_steps(a, "screen")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
