"""Locked local text panel and synchronized request-level timing."""

import json
import math
import re
import subprocess
import time
from importlib.metadata import version

import numpy as np
import torch

from .data import checksum
from .hl_config import digest, seed

TASKS = {"mmlu-pro": "english", "ceval": "chinese", "math-500": "math", "humaneval+": "code"}


def elapsed(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def hardware(device):
    return dict(
        model=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        precision="bf16" if device.type == "cuda" else "fp32",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpus=int(device.type == "cuda"),
        backend="muir",
        context=4096,
    )


def energy(device):
    if device.type != "cuda":
        return None
    try:
        import pynvml as nv

        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        return nv.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000
    except (ImportError, RuntimeError, AttributeError):
        return None
    except Exception as exc:
        if type(exc).__module__ != "pynvml":
            raise
        return None


def performance(pair, corpus, batch, requests, repeats):
    device = pair.low.embed.weight.device
    if requests < 1 or repeats < 1:
        raise ValueError("Empty timing cell")
    seq = []
    for idx in range(corpus.windows("dev")):
        for p in corpus.window(idx, "dev"):
            seq.extend(p["ids"].tolist())
        if len(seq) >= 4096:
            break
    if len(seq) < 4096:
        raise ValueError("Need at least 4096 held-out tokens")
    samples = []
    for length in (512, 2048, 4096):
        x = torch.tensor(seq[:length], device=device)[None].expand(batch, -1)
        pair.generate(x, limit=4)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for repeat in range(repeats):
            for _ in range(math.ceil(requests / batch)):
                s = pair.initial(batch, seed=seed("eval"))
                before = energy(device)
                start = elapsed(device)
                for i in range(0, length, 256):
                    h, s, _, _ = pair.hidden(x[:, i : i + 256], s)
                prefill = elapsed(device)
                y = pair.low.logits(h[:, -1]).argmax(-1)
                first = last = elapsed(device)
                anchor, ordinary = [], []
                for j in range(255):
                    target = anchor if not s.slot else ordinary
                    logits, s = pair.step(y, s)
                    y = logits[:, 0].argmax(-1)
                    now = elapsed(device)
                    target.append(now - last)
                    last = now
                final = energy(device)
                samples.append(
                    dict(
                        length=length,
                        repeat=repeat,
                        prefill_tps=length * batch / (prefill - start),
                        ttft=first - start,
                        seconds=last - start,
                        decode_tps=255 * batch / (last - first),
                        anchor=anchor,
                        ordinary=ordinary,
                        energy=None if before is None or final is None else final - before,
                        peak=torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda"
                        else None,
                    )
                )
    summary = {}
    for length in (512, 2048, 4096):
        cells = [r for r in samples if r["length"] == length]
        fields = {
            k: [s[k] for s in cells] for k in ("ttft", "seconds", "prefill_tps", "decode_tps")
        }
        for field in ("anchor", "ordinary"):
            fields[field] = [v for s in cells for v in s[field]]
        fields["inter_token"] = fields["anchor"] + fields["ordinary"]
        summary[length] = {
            k: dict(zip(("p50", "p95"), np.percentile(v, [50, 95]).tolist()))
            for k, v in fields.items()
        }
    return dict(
        batch=batch,
        summary=summary,
        hardware=hardware(device),
        samples=samples,
        requests=requests,
        repeats=repeats,
        output_tokens=256,
    )


def grade(case, answer, contract):
    if case["suite"] in ("ceval", "mmlu-pro"):
        return answer == case["answer"]
    if case["suite"] == "math-500":
        from math_verify import parse, verify

        if version("math-verify") != contract["math_verify"]:
            raise ValueError("Wrong equivalence scorer")
        return bool(verify(parse(case["answer"]), parse(answer)))
    # A preinstalled, digest-pinned isolated evaluator owns tests and runs untrusted code.
    image = contract["runner"]
    if not re.fullmatch(r"[\w./:-]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("Pin the evaluator image")
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--pids-limit=32",
        "--memory=512m",
        "--cpus=1",
        "--security-opt=no-new-privileges",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=32m",
        image,
    ]
    try:
        result = subprocess.run(
            cmd,
            input=json.dumps({"task_id": case["id"], "completion": answer}),
            text=True,
            capture_output=True,
            check=True,
            timeout=contract["timeout"],
        )
    except subprocess.TimeoutExpired:
        return False
    return json.loads(result.stdout)["passed"] is True


def panel(pair, tok, path, track, batch):
    if path is None:
        raise ValueError("Supply a locked local panel manifest")
    contract = json.loads(path.read_text())
    file = path.parent / contract["items"]
    if checksum(file) != contract["sha256"] or not all(contract["revisions"].get(k) for k in TASKS):
        raise ValueError("Missing panel revision or incorrect digest")
    cases = [json.loads(r) for r in file.read_text().splitlines()]
    if len({r["id"] for r in cases}) != len(cases) or {r["suite"] for r in cases} != set(TASKS):
        raise ValueError("Incomplete or duplicated panel")
    device = pair.device if hasattr(pair, "device") else pair.low.embed.weight.device
    rows = []
    for task, domain in TASKS.items():
        items = [r for r in cases if r["suite"] == task]
        limit = contract["limits"][task]
        choice = task in ("ceval", "mmlu-pro")
        if limit < 1 or (choice and limit != 1):
            raise ValueError("Choice prompts must end at the answer label")
        for i in range(0, len(items), batch):
            block = items[i : i + batch]
            prompts = [tok.encode(r["prompt"], add_special_tokens=False).ids for r in block]
            if any(not x or len(x) + limit > 4096 for x in prompts):
                raise ValueError("Lock exclusions before evaluation")
            ids = [r["id"] for r in block]
            before = energy(device)
            start = elapsed(device)
            if choice:
                scores = pair.choice_logits(prompts, ids)
                results = []
                for logits, r in zip(scores, block):
                    options = r["labels"]
                    labels = [tok.encode(s, add_special_tokens=False).ids for s in options]
                    if r["answer"] not in options or any(len(x) != 1 for x in labels):
                        raise ValueError("Single token option labels required")
                    results.append(labels[int(logits[[x[0] for x in labels]].argmax())])
            else:
                results = pair.generate(prompts, limit, contract["eos"], ids, seed=seed("eval"))
            duration = elapsed(device) - start
            after = energy(device)
            for r, text, tokens in zip(block, prompts, results):
                answer = tok.decode(tokens, skip_special_tokens=True)
                rows.append(
                    dict(
                        id=r["id"],
                        domain=domain,
                        prediction=answer,
                        correct=grade(r, answer, contract),
                        prompt_tokens=len(text),
                        output_tokens=len(tokens),
                        seconds=duration,
                        gpu_seconds=duration / len(block) if device.type == "cuda" else 0.0,
                        energy=None
                        if before is None or after is None
                        else (after - before) / len(block),
                    )
                )
    return dict(
        items=rows,
        hardware=hardware(device),
        panel=digest(contract),
        batch=batch,
        track=track,
        scorers=contract["revisions"],
    )
