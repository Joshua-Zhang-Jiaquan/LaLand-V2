"""Offline bilingual test input. Never use this as a Nex-N3 dataset."""

import argparse
from pathlib import Path

from .data import MIX, build, digest


def rows():
    for src in MIX:
        for i in range(72):
            key = digest(f"{src}/{i}")
            text = f"Entry {key[:16]} describes a field experiment. The sample {key[16:32]} was assigned to group {key[32:]}. "
            if src == "zh_cc":
                text = f"第{i}条观测记录编号为{key[:16]}。实验小组记录了样品{key[16:32]}和地点{key[32:]}。"
            if src.startswith("qa_"):
                row = {
                    "messages": [
                        {"role": "user", "content": text + f"What is {i} plus two?"},
                        {
                            "role": "assistant",
                            "reasoning_content": f"{i}+2={i + 2}",
                            "content": str(i + 2),
                        },
                    ]
                }
            else:
                row = {"text": text}
            row["split"] = "train" if i < 64 else "val" if i < 68 else "test"
            yield src, f"{src}/{i}", row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    build(cli.parse_args().out, rows(), "fixture-v1", size="tiny", fixture=True)
