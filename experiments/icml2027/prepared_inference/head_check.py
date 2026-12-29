"""Optional one-shot CPU head test. The large table runs only under explicit memory guards."""

from dataclasses import asdict
import json
from pathlib import Path
import resource
import sys

import torch

from architecture import build_model, preset
from .audit import same
from .replica import prepared


def _memory():
    status = Path("/proc/self/status").read_text().splitlines()
    stats = Path("/sys/fs/cgroup/memory.stat").read_text().splitlines()
    anon = next(int(x.split()[1]) for x in stats if x.startswith("anon "))
    values = {
        line.split()[0].strip(":"): int(line.split()[1]) * 1024
        for line in status
        if line.startswith(("VmHWM:", "VmRSS:", "VmSize:"))
    }
    return anon, values


def _head():
    cfg = preset("tiny", embed_width=256, text_vocab=248070, vocab_size=248320, mask_id=248319)
    m = build_model(cfg).eval()
    ids = torch.tensor([[0, 1, 2, cfg.text_vocab - 1, cfg.mask_id]])
    h = torch.randn(2, cfg.d_model)
    with torch.no_grad():
        # Force two equal columns in the final output. Parameter sharing occurs through
        # one native table and a single input projection used in both directions.
        m.table.weight[1].copy_(m.table.weight[0])
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        x = m.embed(ids)
        expected = m.logits(h)
        same(expected[:, 0], expected[:, 1])
        with prepared(m) as r:
            output = r.logits(h)
            same(x, r._replica.embed(ids))
            same(expected, output)
            return dict(
                synthetic=True,
                hidden=cfg.d_model,
                embed_width=cfg.embed_width,
                table_rows=cfg.vocab_size,
                text_rows=cfg.text_vocab,
                logits_compared=output.numel(),
                equal_bits=True,
                layout=asdict(r.layout),
            )


def main():
    torch.set_num_threads(1)
    anon, _ = _memory()
    if anon > 10 * 2**30:
        raise SystemExit("skipped because system anonymous memory exceeds 10 GiB")
    torch.manual_seed(731)
    # Warm up small matrix dispatch before setting a subprocess-only allocation cap.
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        build_model(preset("tiny", embed_width=256)).eval().logits(torch.randn(2, 32))
    anon, status = _memory()
    budget = 550 * 2**20
    if anon > 10 * 2**30 or status["VmHWM"] + budget > 1152 * 2**20:
        raise SystemExit("skipped because headroom is insufficient")
    old = resource.getrlimit(resource.RLIMIT_AS)
    limit = status["VmSize"] + budget
    if old[0] != resource.RLIM_INFINITY:
        limit = min(limit, old[0])
    resource.setrlimit(resource.RLIMIT_AS, (limit, old[1]))
    try:
        row = _head()
    finally:
        resource.setrlimit(resource.RLIMIT_AS, old)
    print(json.dumps(row, sort_keys=True, indent=2))
    print("peak_kib", _memory()[1]["VmHWM"] // 1024, file=sys.stderr)


if __name__ == "__main__":
    main()
